"""Recompute the heat-factor regression, transfer test, feasibility counts and noiseless-filter checks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def agree(a, b, label):
    if not np.allclose(a, b, rtol=3e-10, atol=3e-10, equal_nan=False):
        raise ValueError(label)


def factors(results, estimates):
    folder = results / "heat_factors"
    reference = read(estimates / "transfer/heat_factor_analysis.json")
    rule = read(estimates / "transfer/heat_transfer_rule.json")
    design, responses, classifiers, clusters, parents = [], [], [], [], set()
    signed = {}
    for key, rec in enumerate(sorted(folder.glob("*.json"))):
        m = read(rec)
        f = rec.with_suffix(".npz")
        if digest(f) != m["sha256"]:
            raise ValueError(f)
        with np.load(f, allow_pickle=False) as z:
            ids = z["parent_id"].astype(str).tolist()
            if len(ids) != 64 or len(set(ids)) != 64 or parents.intersection(ids):
                raise ValueError(f)
            parents.update(ids)
            raw = z["generation"]
            delta = 100 * (z["normalized_none_episode_cost"] - z["original_none_episode_cost"]) / z["base_episode_cost"].mean()
            design.append(np.column_stack((np.ones(64), np.full(64, np.log(m["horizon"])), np.log(raw[:, 8]), raw[:, 0])))
            classifiers.append(np.column_stack((np.ones(64), np.log(raw[:, 9]), raw[:, 0])))
            clusters.extend([key] * 64)
            responses.append(delta)
            signed[m["horizon"], m["decay"], m["input_level"]] = float(delta.mean())
    if len(parents) != 4800 or len(signed) != 75:
        raise ValueError("Heat factorial population mismatch")
    for row in reference["conditions"]:
        agree(signed[row["horizon"], row["decay"], row["design_input"]], row["N"], "Heat cell contrast")
    x, y = np.vstack(design), np.concatenate(responses)
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    agree(b, reference["coefficients"], "Heat coefficients")
    g = np.array(clusters)
    u = y - x @ b
    scores = np.stack([x[g == k].T @ u[g == k] for k in range(75)])
    inverse = np.linalg.inv(x.T @ x)
    covariance = inverse @ (scores.T @ scores) @ inverse * (75 / 74) * ((len(y)-1)/(len(y)-x.shape[1]))
    v = np.array([0., 1., -1., 0.])
    half = student_t.ppf(.975, 74) * np.sqrt(v @ covariance @ v)
    ci = [float(v @ b - half), float(v @ b + half)]
    agree(ci, reference["difference_horizon_minus_rate_ci95"], "Difference of slopes")
    theta = np.linalg.lstsq(np.vstack(classifiers), y, rcond=None)[0]
    agree(theta, rule["coefficients"], "Heat-derived transfer rule")
    return dict(parents=len(parents), cells=len(signed), coefficients=b.tolist(), coefficient_difference_ci95=ci,
                transfer_coefficients=theta.tolist())


def transfer(results, estimates, theta):
    base = results / "reaction_diffusion"
    seal = read(base / "inputs/prediction_freeze.json")
    ref = read(estimates / "transfer/reaction_readout.json")
    reference_cells = {c["cell"]: c for c in ref["cells"]}
    if not seal["created_before_closed_loop_outcomes"] or len(reference_cells) != 36:
        raise ValueError("Missing held-out reaction design")
    rng = np.random.default_rng(2026120345)
    hits = all_harm = all_safe = predicted_harm = total = 0
    parents = set()
    for cell in seal["cohorts"]:
        population = base / "inputs" / cell["file"]
        outcome = base / "results" / (cell["label"] + ".npz")
        receipt = read(outcome.with_suffix(".json"))
        if cell["sha256"] != digest(population) or receipt["result_sha256"] != digest(outcome):
            raise ValueError(cell["label"])
        with np.load(population,allow_pickle=False) as pop, np.load(outcome,allow_pickle=False) as z:
            ids = pop["parent_id"].astype(str).tolist()
            if ids != z["parent_id"].astype(str).tolist() or len(ids) != len(set(ids)) or parents.intersection(ids):
                raise ValueError("Overlapping or mismatched reaction populations")
            parents.update(ids)
            for method in receipt["arms"]:
                agree(z[method + "_cost"], z[method + "_components"].sum(axis=1), method)
            if cell["role"] == "development":
                if (z["tail_feedback_cost"] - z["base_true_cost"]*(1+1e-6)).max() > 0 or z["tail_feedback_bellman"].max() > 0:
                    raise ValueError("Exact-model reaction control check")
                continue
            expected = reference_cells[cell["label"]]
            predicted = np.dot(theta, [1., np.log(cell["mean_r"]), cell["mean_realized_input"]])
            agree(predicted, cell["predicted_pp"], "Sealed prediction")
            if bool(predicted > 0) != cell["predicted_harm"]:
                raise ValueError("Sealed class mismatch")
            stable = z["stable"]
            if not np.array_equal(stable, pop["rate"] > 0):
                raise ValueError("Incorrect stability stratum")
            for stratum, ix in (("stable", stable), ("unstable", ~stable)):
                n = int(ix.sum())
                if expected["strata"][stratum]["n"] != n:
                    raise ValueError("Cluster size")
                if n == 0:
                    continue
                idx = rng.integers(0, n, (10000, n))
                delta = 100*(z["normalized_cost"][ix] - z["original_cost"][ix])
                baseline = z["base_cost"][ix]
                ci = np.quantile(delta[idx].mean(axis=1)/baseline.mean(), [.025, .975])
                joint = np.quantile(delta[idx].mean(axis=1)/baseline[idx].mean(axis=1), [.025, .975])
                report = expected["strata"][stratum]["N"]
                agree(ci, report["ci95"], "Reaction interval")
                agree(joint, report["ci95_joint_B0"], "Reaction joint-denominator interval")
                if stratum == "stable":
                    harmful, harmless = bool(ci[0] > 0), bool(ci[1] < 3)
                    all_harm += harmful
                    all_safe += harmless
                    hits += harmful if cell["predicted_harm"] else harmless
            predicted_harm += cell["predicted_harm"]
            total += len(ids)
    agree([hits, all_harm/36, all_safe/36, total],
          [ref["hits"], ref["always_predict_harmful_hit_fraction"], ref["always_predict_harmless_hit_fraction"],
           ref["independent_confirmation_parents"]], "Independent reaction result")
    return dict(parents=total, cells=36, classified_harmful=predicted_harm, correct=hits, always_harmful_correct=all_harm)


def feasibility(results):
    folder = results / "constraint_optimum"
    ref = read(folder/"summary.json")
    ids = set()
    events = clean = feasible = 0
    gaps = []
    for f in sorted(folder.glob("parent_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            pid = str(z["parent_id"])
            if pid in ids:
                raise ValueError("Repeated constraint scenario")
            ids.add(pid)
            lo, hi = z["lp_bounds"]
            if lo > hi + 1e-8:
                raise ValueError("Inverted feasibility interval")
            feasible += bool(hi <= 1e-7)
            gap = float(z["certified_gap"])
            agree(float(z["qp_cost"])-float(z["valid_cost_lower_bound"]),gap,"Offline cost interval")
            gaps.append(gap)
            event, no_event = bool(z["optimal_event_certified"]), bool(z["optimal_no_event_certified"])
            if event and no_event:
                raise ValueError("Conflicting event certificates")
            events += event
            clean += no_event
    agree([len(ids), feasible, events, clean, max(gaps)],
          [ref["parents"], ref["lp_zero"], ref["certified_events_at_exact_optimum"],
           ref["certified_no_events_at_exact_optimum"], ref["qp_max_certified_gap"]], "Heat feasibility results")
    return dict(parents=len(ids), hard_feasible=feasible, soft_optimum_events=events,
                soft_optimum_event_free=clean, largest_cost_gap=max(gaps))


def estimators(results):
    folder = results / "estimators"
    output = {}
    for sys in ("burgers", "heat"):
        report = read(folder/(sys+"_noiseless.json"))
        for row in report["rows"]:
            matches = [f for f in folder.glob(sys+"_check_*.npz") if digest(f) == row["raw_sha256"]]
            if len(matches) != 1:
                raise ValueError("Missing estimator check")
            with np.load(matches[0], allow_pickle=False) as z:
                raw = z["diagnostics"]
                if len(raw) != len(set(z["parent_id"].astype(str))):
                    raise ValueError("Repeated filter scenarios")
                terminal = int(raw[:,5].sum())
                rmse = float(np.sqrt(raw[:,0].sum()/raw[:,2].sum()))
                agree([terminal,rmse],[row["parents_terminal_within_1p1_truncation"],row["pooled_nrmse"]],"Sensor estimates")
                output[f"{sys}_{row['order']}"] = dict(parents=len(raw),within_truncation=terminal,pooled_nrmse=rmse)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path, help="Extracted distribution root")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    results=args.root/"runs/horizon_and_estimation/results"
    estimates=args.root/"records/estimates"
    heat=factors(results,estimates)
    report=dict(heat_factors=heat, reaction_transfer=transfer(results,estimates,heat["transfer_coefficients"]),
                heat_bounds=feasibility(results), noiseless_filters=estimators(results))
    if args.output:
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
