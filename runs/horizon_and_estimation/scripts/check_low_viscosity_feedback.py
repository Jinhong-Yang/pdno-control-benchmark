"""Replay the low-viscosity feedback baseline and score frozen P models on its common snapshots."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from burgers_continuation import Stream
from heldout_observer import save_json, sha
from low_viscosity_resolution import PLANTS, SCORES, SEEDS, TICKS, VISCOSITIES, compare_ranking, layout, selection, snapshots, spatial_grid, values
from select_burgers_development import Plant


def pulse(e, seeds, points):
    result = [e.truth_pulse(int(seed), points) for seed in seeds]
    return np.stack([np.zeros(points) if field is None else field for field in result])


def trajectory(e, ids, initial, nu, seeds, points, actions=None):
    plant = Plant(nu, points)
    field = spatial_grid(initial.astype(np.float64), points)
    previous = np.zeros((len(ids), 2))
    costs = np.zeros((len(ids), 4))
    disturbance = pulse(e, seeds, points)
    tick_actions, fields = [], []
    if actions is None:
        if points != 256:
            raise ValueError("Only the common 256-point feedback path generates actions")
        stream = Stream(e, ids, ["locked_coefficient_ood"] * len(ids), layout(nu))
    for tick in range(200):
        if actions is None:
            fields.append(field)
            _, u = stream.observe(field, tick, previous)
            tick_actions.append(u)
            for history, action in zip(stream.actions, u):
                history.append(action.copy())
        else:
            u = actions[:, tick]
        field = plant.advance(field, u, disturbance if tick == 100 else 0.)
        costs += np.column_stack(((field**2).mean(1), .01*(u**2).sum(1),
                                  .05*((u-previous)**2).sum(1), 10*(np.maximum(np.abs(field)-1.2, 0.)**2).mean(1)))
        previous = u
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite baseline cost")
    if actions is None:
        return costs, np.stack(tick_actions, axis=1), np.stack(fields, axis=1)
    return costs


def load_once(directory, name, identity, calculate):
    path, meta = directory / (name + ".npz"), directory / (name + ".json")
    if meta.is_file():
        proof = json.loads(meta.read_text(encoding="utf-8"))
        if proof["identity"] != identity or sha(path) != proof["result_sha256"]:
            raise ValueError(meta)
    else:
        started = time.perf_counter()
        arrays = calculate()
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
        save_json(meta, dict(identity=identity, result_sha256=sha(path), seconds=time.perf_counter()-started))
    with np.load(path, allow_pickle=False) as result:
        return {key:result[key] for key in result.files}


@torch.inference_mode()
def model_ranks(e, models, ids, nu, baseline, count):
    _, commands, prev, observed, parents, ticks = snapshots(e, ids, nu, baseline["states"], baseline["actions"], count)
    _, tau = e._grid("burgers", torch.device("cpu"))
    out = dict(commands=commands, parent_id=parents, tick=ticks)
    for seed, model in models.items():
        for points in SCORES:
            x = torch.arange(points, dtype=torch.float32)/points
            batches = []
            for lo in range(0, len(parents), 8):
                sl = slice(lo, lo+8)
                obs = {k:torch.as_tensor(np.stack([v[k] for v in observed[sl]])) for k in e.OBS_KEYS}
                forecast = model(obs, torch.as_tensor(commands[sl]), x, tau).numpy()
                batches.append(np.stack([values(forecast, commands[sl], prev[sl], original) for original in (True,False)]))
            out[f"P{seed}_s{points}"] = np.concatenate(batches, axis=1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    archive, run = args.archive.resolve(), args.run.resolve()
    root = archive.parents[1]
    sys.path.insert(0, str(archive / "scripts"))
    import evaluation_v2 as e
    from pdno.data import generate

    src = Path(__file__).resolve().parents[1] / "inputs/shift_initials.npz"
    with np.load(src, allow_pickle=False) as z:
        ix, nu = selection(z["parent_id"], z["nu"])
        ids, seeds = z["parent_id"][ix].astype(str), z["disturbance_seed"][ix]
        initial = z["state_true"][ix, 0]
    config = json.loads((archive / "config/control_protocol.json").read_text())
    ck = {s:next(v for v in config["jobs"] if v["pde"]=="burgers" and v["predictor"]=="P" and v.get("seed")==s) for s in SEEDS}
    model_sha = {str(s):sha(root / v["checkpoint"]) for s,v in ck.items()}
    frozen = json.loads((archive / "evidence/heldout_policy.json").read_text())["original_models"]["burgers_P"]
    bindings = {v["seed"]:(v["checkpoint"],v["checkpoint_sha256"]) for v in frozen}
    if any((v["checkpoint"], model_sha[str(s)]) != bindings[s] for s,v in ck.items()):
        raise ValueError("Archived checkpoint differs from the original specification")
    directory = run / "results/low_viscosity_reference_cpu"
    directory.mkdir(exist_ok=True, parents=True)
    scripts = Path(__file__).resolve().parent
    programs = [Path(__file__), scripts/"low_viscosity_resolution.py", scripts/"select_burgers_development.py",
                scripts/"burgers_continuation.py", Path(e.__file__), Path(e.legacy.__file__), Path(generate.__file__),
                Path(sys.modules[e.truth_pulse.__module__].__file__)]
    plan = dict(device="CPU", source_sha256=sha(src), ids=ids.tolist(), assigned_viscosity=nu.tolist(),
                code_sha256={f.name:sha(f) for f in programs}, checkpoints=model_sha, ticks=list(TICKS), plant_grids=list(PLANTS))
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        def baseline_run():
            costs, actions, states = trajectory(e, ids, initial, nu, seeds, 256)
            return dict(parent_id=ids, components=costs, actions=actions, states=states)
        base = load_once(directory, "common_feedback", plan, baseline_run)
        if (not np.array_equal(base["parent_id"], ids) or base["actions"].shape != (16,200,2)
                or base["states"].shape != (16,200,256)):
            raise ValueError("Invalid common feedback path")
        replay_means = {}
        for n in PLANTS:
            rec = load_once(directory, f"fixed_actions_{n}", plan,
                            lambda:dict(parent_id=ids, components=trajectory(e, ids, initial, nu, seeds, n, base["actions"])))
            if n==256:
                np.testing.assert_array_equal(rec["components"], base["components"])
            replay_means[str(n)] = {str(v):float(rec["components"][nu==v].sum(1).mean()) for v in VISCOSITIES}
        models = {s:e.load_controller("P","burgers",s,root / v["checkpoint"],torch.device("cpu")) for s,v in ck.items()}
        rows = []
        for count in (10, 50):
            rec = load_once(directory, f"fitted_scores_{count}", plan,
                            lambda:model_ranks(e, models, ids, nu, base, count))
            if not np.array_equal(rec["parent_id"], np.tile(ids,len(TICKS))) or not np.array_equal(rec["tick"],np.repeat(TICKS,len(ids))):
                raise ValueError("The ranking snapshots differ from the registered feedback parents and ticks")
            for seed in SEEDS:
                for n in SCORES:
                    for j, scale in enumerate(("original","normalized")):
                        for label, take in [("both",np.ones(len(rec["tick"]),bool))]+[(str(v),np.tile(nu,len(TICKS))==v) for v in VISCOSITIES]:
                            row = compare_ranking(rec[f"P{seed}_s512"][j,take], rec[f"P{seed}_s{n}"][j,take], rec["commands"][take])
                            rows.append(dict(seed=seed, K=count, score_grid=n, scale=scale, viscosity=label, **row))
        coarse = [v for v in rows if v["viscosity"]=="both" and v["score_grid"] in (128,256) and v["agreement"] is not None]
        report = dict(plan=plan, parents=len(ids), decision_snapshots=len(ids)*len(TICKS),
                      baseline_mean_cost_by_viscosity_and_grid=replay_means, learned_ranking_cells=rows,
                      lowest_pooled_non_tie_agreement=min(v["agreement"] for v in coarse),
                      result_sha256={f.name:sha(f) for f in sorted(directory.glob("*.npz"))},
                      scope="CPU feedback denominator and learned-score spatial refinement on the frozen shift scenarios; full H200 reference-policy and cost comparisons are evaluated separately.")
        save_json(directory/"summary.json", report)
    print("Baseline fixed-action means:", replay_means, flush=True)
    print(len(rows),"learned ranking cells; lowest pooled non-tie agreement",report["lowest_pooled_non_tie_agreement"], flush=True)


if __name__ == "__main__":
    main()
