"""Score the nonnegative-heat development cohort at full plant resolution."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from heat_rollout import HeatPlant, action_class, advance, base_action, cost_components, planned_scores, plans


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scipy_roll(plant, initial, previous, command, holds, goal, intercept, steps):
    q, last = initial.copy(), previous.copy()
    total = 0.
    for j in range(steps):
        if j < holds:
            u = command
        else:
            u = np.clip(intercept - plant.feedback @ q, np.maximum(0, last-.10), np.minimum(1, last+.10))
        q = plant.scipy_step(q, u)
        exceedance = np.maximum(-q, 0)**2 + np.maximum(q - plant.bound, 0)**2
        total += (np.mean((q-goal)**2) + 10*np.mean(exceedance) +
                  .01*np.sum(u**2) + .05*np.sum((u-last)**2))
        last = u
    return total


class Observations:
    def __init__(self, engine, parent, material, ticks, stress):
        self.lib = engine
        self.material = material
        self.schedule = engine._schedule(parent, 200, stress)
        self.sensor = np.zeros((ticks, 16), np.float32)
        self.images = [None]*ticks
        self.actions = []
        self.indices = np.arange(16)
        self.basis = {}
        self.goalcoef = None

    def at(self, q, t, goal, previous, plant, intercept, need_model, modes=7, input_weight=.1):
        e, spec = self.lib, self.schedule
        self.sensor[t] = e._sensor_at(q, "heat", spec["sensor_noise"][t])
        if not spec["image_drop"][t]:
            self.images[t] = e._image_at(q, "heat", spec, t)
        if need_model:
            obs, _ = e._obs_for_tick(self.actions, t, "heat", self.material, goal, spec, self.sensor, self.images)
        else:
            obs = None
        # Reproduce the archived ridge estimate from exactly the most recent
        # delivered readings. Every archived image mask removes whole columns.
        cap = spec["sensor_capture"][t]
        valid = cap >= 0
        values = self.sensor[cap[valid], self.indices[valid]].astype(float)
        xs = np.linspace(1/257, 256/257, 16)[valid]
        ic = int(spec["image_capture"][t])
        if ic >= 0:
            image, mask = self.images[ic]
            cols = mask[0]
            if not np.all(mask == cols[None, :]):
                raise ValueError("Unexpected row-specific instrument mask")
            med = np.median(image[:, cols].astype(float), axis=0)
            values = np.r_[values, (med-0.5)*2.]
            xs = np.r_[xs, (np.arange(1, 65)/65)[cols]]
        key = (modes, xs.tobytes())
        if key not in self.basis:
            mat = np.sin(np.pi * xs[:, None] * np.arange(1, modes+1))
            self.basis[key] = np.linalg.solve(mat.T@mat + 1e-3*np.eye(modes), mat.T)
        coef = self.basis[key] @ values
        if modes == 7 and input_weight == .1:
            gain = plant.gain
        else:
            from tuned_linear import _heat_gain
            gain, forcing, rates = _heat_gain(plant.kappa, plant.decay, modes, input_weight)
            mat = np.sin(np.pi*plant.x[:, None]*np.arange(1, modes+1))
            g = np.linalg.lstsq(mat, goal, rcond=None)[0]
            intercept = np.linalg.lstsq(forcing, rates*g, rcond=None)[0] + gain@g
        nominal = np.clip(intercept-gain@coef, np.maximum(0., previous-.1), np.minimum(1., previous+.1))
        return nominal, obs


def reconstruct(observer, observation, engine):
    import torch
    tensors = {k: torch.as_tensor(np.asarray(observation[k])[None]) for k in engine.OBS_KEYS}
    x = torch.arange(1, 257, dtype=torch.float32)/257
    with torch.inference_mode():
        return observer.predict_initial(tensors, x)[0].numpy().astype(float)


def episode(engine, observer, data, row, cell, stop):
    from pdno.controllers.linear import _heat_gain
    parent = str(data["parent_id"][row])
    kappa, decay = (float(data[k][row]) for k in ("kappa", "decay"))
    plant = HeatPlant(kappa, decay, engine.QMAX_HEAT, _heat_gain)
    q = np.ascontiguousarray(data["initial"][row], dtype=float)
    initial = q.copy()
    goals = np.ascontiguousarray([data["goal"][row], data["goal_step_field"][row]], dtype=float)
    goal_parameters = [plant.goal_terms(g) for g in goals]
    switch = int(data["goal_step_tick"][row])
    material = np.array([kappa, decay, 0, 1, .1, .02, .16, 128], np.float32)
    obs_gen = Observations(engine, parent, material, stop, str(data["role"][row]) == "locked_delay_dropout")
    previous = np.full(2, .4)
    carry_action, carry_steps = previous.copy(), -1
    actions, components = np.empty((stop, 2)), np.empty((stop, 4))
    Q, choice, category = np.empty(stop), np.empty(stop, np.int16), np.empty(stop, np.int8)
    cfg_h, model, score, remedy = cell["horizon"], cell["predictor"], cell["score"], cell["remedy"]
    is_base = model in ("base_true", "base_observed", "base_tuned", "initial_hold", "steady_command", "zero_input")
    is_tail = remedy.startswith("tail")
    use_carry = remedy == "tail_feedback_remainder"
    open_error = np.nan
    base_check = np.nan
    needs_obs = model == "reconstructed_state"
    counter = 0
    for t in range(stop):
        goal_id = int(switch >= 0 and t >= switch)
        goal = goals[goal_id]
        intercept, steady = goal_parameters[goal_id]
        ht = min(cfg_h, 200-t)
        nominal, obs = obs_gen.at(q, t, goal, previous, plant, intercept, needs_obs,
                                  modes=cell.get("modes", 7), input_weight=cell.get("input_weight", .1))
        if cell.get("audit_observation", False) and t in (0, 1, 7, 35, 99, 100, 197, 199):
            full, _ = engine._obs_for_tick(obs_gen.actions, t, "heat", material, goal, obs_gen.schedule,
                                           obs_gen.sensor, obs_gen.images)
            archived = engine.nominal_lqr_action(full, "heat", previous)
            if np.max(np.abs(archived - nominal)) > 1e-7:
                raise ValueError(("observation action mismatch", parent, t, archived, nominal))
            counter += 1
        if is_base:
            if model == "base_true":
                u = base_action(q, previous, intercept, plant.feedback)
            elif model == "initial_hold":
                u = np.full(2, .4)
            elif model == "steady_command":
                u = np.clip(steady, np.maximum(0., previous-.1), np.minimum(1., previous+.1))
            elif model == "zero_input":
                u = np.zeros(2)
                if t == 0:
                    previous = u.copy()
            else:
                u = nominal
            Q[t], choice[t], kind = np.nan, -1, "command"
        else:
            prior = reconstruct(observer, obs, engine) if needs_obs else q
            commands, holds, kinds = plans(previous, nominal, ht, use_carry, remedy == "tail_no_command",
                                           carry_action, carry_steps)
            extra = .05*(ht-1) if score == "original" else 0.
            if "slew_weight" in cell:
                extra = ht*cell["slew_weight"] - .05
            vals, first = planned_scores(prior, previous, commands, holds, ht, 200-t, is_tail,
                                         goal, intercept, steady, remedy == "steady_effort", extra,
                                         plant.bound, plant.r, plant.c, plant.inverse, plant.forcing, plant.feedback)
            sel = int(np.argmin(vals))
            Q[t], choice[t], u, kind = vals[sel], sel, first[sel], kinds[sel]
            if t == 0 and is_tail and "command" in kinds and not needs_obs:
                ix = kinds.index("command")
                direct = scipy_roll(plant, initial, previous, commands[ix], ht, goal, intercept, 200)
                predicted = vals[ix] - extra*np.sum((first[ix]-previous)**2)
                open_error = abs(predicted - direct)/max(abs(direct), np.finfo(float).tiny)
            carry_steps = max(int(holds[sel]) - 1, 0)
            carry_action = commands[sel].copy()
        category[t] = action_class(u, nominal, previous, kind)
        actions[t] = u
        nxt = np.empty_like(q)
        advance(q, nxt, u, plant.r, plant.c, plant.inverse, plant.forcing)
        components[t] = cost_components(nxt, u, previous, goal, plant.bound)
        obs_gen.actions.append(u.copy())
        q, previous = nxt, u.copy()
    exact = switch < 0 and not needs_obs
    if is_tail and exact and stop == 200:
        base_check = scipy_roll(plant, initial, np.full(2, .4), np.full(2, .4), 0, goals[0],
                                goal_parameters[0][0], 200)
    if is_tail and stop == 200:
        bellman = np.r_[Q[1:], 0.] - Q + components.sum(axis=1)
    else:
        bellman = np.full(stop, np.nan)
    if is_tail and np.isfinite(open_error) and open_error > 1e-9:
        raise ValueError(("open-loop score", parent, open_error))
    if is_tail and use_carry and exact and score == "normalized" and stop == 200:
        if (bellman-1e-9*np.abs(Q)).max() > 0 or components.sum() > base_check*(1+1e-6):
            raise ValueError(("rollout inequality", parent, bellman.max(), components.sum(), base_check))
    return {"parent_id": parent, "episode_cost": components.sum(), "cost_components": components.sum(axis=0),
            "action": actions, "selected_index": choice, "selected_type": category, "selected_score": Q,
            "step_cost": components.sum(axis=1), "bound_fraction": np.mean(((actions<=1e-12)|(actions>=1.-1e-12)).any(axis=1)),
            "goal_switch": switch, "open_loop_relative_error": open_error, "base_true_cost_fixed_goal": base_check,
            "bellman_residual": bellman, "observation_checks": counter}


def configurations():
    cells = []
    def append(h, pred, score, remedy, **kwargs):
        label = f"{pred}_{score}_{remedy}_h{h}"
        if "slew_weight" in kwargs:
            label += "_w" + str(kwargs["slew_weight"]).replace(".", "p")
        cells.append(dict(id=label, horizon=h, predictor=pred, score=score, remedy=remedy, **kwargs))
    for model in ("base_true", "base_observed", "initial_hold", "steady_command", "zero_input"):
        append(8, model, "realized", "none")
    for h in (8, 4, 16):
        for remedy in ("none", "tail", "tail_no_command", "steady_effort", "tail_feedback_remainder"):
            for pred in ("true_state", "reconstructed_state"):
                if pred == "reconstructed_state" and remedy == "tail_no_command":
                    continue
                for score in ("normalized", "original"):
                    append(h, pred, score, remedy)
    for h in (8, 16):
        for weight in (.05, .1, .2, .4):
            for pred in ("true_state", "reconstructed_state"):
                append(h, pred, "specified_slew", "none", slew_weight=weight)
    return cells


def load_inputs(path, limit):
    with np.load(path, allow_pickle=False) as z:
        ix = np.argsort(z["parent_id"].astype(str), kind="stable")[:limit]
        if ix.size != limit:
            raise ValueError("Input cohort is smaller than requested")
        data = {k: z[k][ix] for k in ("parent_id", "role", "kappa", "decay", "goal")}
        data["initial"] = z["state_true"][ix, 0]
        data["goal_step_field"] = z["goal_step_field"][ix] if "goal_step_field" in z else data["goal"]
        data["goal_step_tick"] = z["goal_step_tick"][ix] if "goal_step_tick" in z else np.full(limit, -1)
        return data


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--archive", type=Path, required=True)
    arg.add_argument("--population", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--observer", type=Path, required=True)
    arg.add_argument("--workers", type=int, default=4)
    arg.add_argument("--roster", choices=["smoke", "core", "all"], default="all")
    args = arg.parse_args()
    sys.path.insert(0, str(args.archive.resolve()/"scripts"))
    import evaluation_v2 as engine
    import torch
    args.output.mkdir(parents=True, exist_ok=True)
    checksum = sha(args.population)
    checkpoint_hash = sha(args.observer)
    source_hash = {p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name("heat_rollout.py")]}
    source_hash.update({p.name: sha(p) for p in (Path(engine.__file__), Path(engine.legacy.__file__))})
    if args.roster == "smoke":
        cells = [dict(id="fixed_goal_rollout_check", horizon=8, score="normalized", remedy="tail_feedback_remainder",
                      predictor="true_state", audit_observation=True)]
        n = 2
    else:
        n = 128
        cells = configurations()
        params = json.loads((args.archive/"evidence"/"heldout_policy.json").read_text())["B0_tuned"]["heat"]
        cells.insert(2, dict(id="base_tuned", horizon=8, predictor="base_tuned", score="realized", remedy="none",
                             modes=params["modes"], input_weight=params["input_weight"]))
        if args.roster == "core":
            cells = [c for c in cells if c["horizon"]==8 and c["predictor"]!="reconstructed_state"
                     and c["score"]!="specified_slew"]
    data = load_inputs(args.population, n)
    observer = engine._Observer("heat")
    engine.load_state_with_normalizer_defaults(observer, torch.load(args.observer, map_location="cpu", weights_only=True)["state_dict"])
    observer.eval()
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for cell in cells:
            out = args.output/(cell["id"] + ".npz")
            receipt = out.with_suffix(".json")
            if receipt.exists():
                prior = json.loads(receipt.read_text())
                if (prior["sha256"] != sha(out) or prior["source_sha256"] != source_hash or
                    prior["config"] != cell or prior["input_sha256"] != checksum or prior["observer_sha256"] != checkpoint_hash):
                    raise RuntimeError("Existing result identity mismatch: " + str(out))
                continue
            start = time.perf_counter()
            rows = list(pool.map(lambda i: episode(engine, observer, data, i, cell, 200), range(n)))
            arrays = {key: np.stack([v[key] for v in rows]) for key in rows[0]}
            if not np.isfinite(arrays["episode_cost"]).all() or len(np.unique(arrays["parent_id"])) != n:
                raise ValueError("Incomplete cohort")
            tmp = out.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, out)
            elapsed = time.perf_counter()-start
            record = {"config": cell, "n": n, "ticks": 200, "seconds": elapsed,
                      "input_sha256": checksum, "observer_sha256": checkpoint_hash,
                      "sha256": sha(out), "source_sha256": source_hash, "mean_cost": float(arrays["episode_cost"].mean()),
                      "numpy": np.__version__, "torch": torch.__version__, "python": platform.python_version(),
                      "device": "CPU", "workers": args.workers, "forecast_grid": 256, "plant_grid": 256,
                      "forecast_information": "Only the currently delivered goal; a goal update is available at its actual decision time.",
                      "categories": ["offset", "hold", "nominal command", "feedback", "remainder"],
                      "classification": "Value within 1e-7, nominal command first, then hold, then grid; path origin retained separately."}
            temp = receipt.with_suffix(".partial.json")
            temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
            os.replace(temp, receipt)
            print(cell["id"], n, record["mean_cost"], round(elapsed, 2), flush=True)


if __name__ == "__main__":
    main()
