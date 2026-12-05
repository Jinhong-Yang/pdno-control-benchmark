"""Recalculate the primary P minus true-state reference comparison on the archived paired costs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_result(system, data, seed):
    group = sorted((row for row in data if row["pde"] == system), key=lambda row: row["scenario_id"])
    if len(group) != 384 or len({row["scenario_id"] for row in group}) != len(group):
        raise ValueError(f"Invalid paired scenario IDs for {system}")
    columns = ("P_s11", "P_s23", "P_s37", "O-cand-state", "B0_sna")
    values = np.array([[float(row[key]) for key in columns] for row in group])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scenario cost")
    learned, reference, feedback = values[:, :3].mean(axis=1), values[:, 3], values[:, 4]
    difference = learned - reference
    denom = feedback.mean()
    if denom <= 0:
        raise ValueError("Invalid feedback mean")
    indices = np.random.Generator(np.random.PCG64(seed)).integers(0, len(group), size=(10000, len(group)))
    raw = difference[indices].mean(axis=1)
    joint_base = feedback[indices].mean(axis=1)
    if np.any(joint_base <= 0):
        raise ValueError("Invalid resampled feedback denominator")
    for start in range(0, len(indices), 250):
        chunk = indices[start:start + 250]
        counts = np.stack([np.bincount(draw, minlength=len(group)) for draw in chunk])
        weighted = ((counts @ learned) - (counts @ reference)) / len(group)
        np.testing.assert_allclose(weighted, raw[start:start + len(chunk)], atol=3e-14, rtol=1e-10)
        np.testing.assert_allclose(counts @ feedback / len(group), joint_base[start:start + len(chunk)], atol=3e-14, rtol=1e-10)
    def limits(draws):
        return np.quantile(draws, (0.025, 0.975), method="linear")
    raw_low, raw_high = limits(raw)
    fixed_low, fixed_high = limits(100 * raw / denom)
    joint_low, joint_high = limits(100 * raw / joint_base)
    return dict(n=len(group), P_mean_cost=learned.mean(), RS_true_mean_cost=reference.mean(),
                B0_mean_cost=denom, raw_difference=difference.mean(), raw_ci_low=raw_low, raw_ci_high=raw_high,
                contrast_pp=100 * difference.mean() / denom, fixed_ci_low_pp=fixed_low, fixed_ci_high_pp=fixed_high,
                joint_ci_low_pp=joint_low, joint_ci_high_pp=joint_high, bootstrap_seed=seed, bootstrap_draws=len(indices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new JSON file for the recomputed estimates")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "data"
    paired = root / "paired_contrast"
    plan = json.loads((paired / "PAIRED_ANALYSIS_PLAN.json").read_text(encoding="utf-8"))
    data = rows(paired / "PAIRED_SCENARIO_COSTS.csv")
    benchmarks = rows(root / "control_all_methods.csv")
    expected = {row["pde"]: row for row in rows(paired / "PAIRED_CONTRAST_RESULTS.csv")}
    results = {}
    for system in ("burgers", "heat"):
        calc = paired_result(system, data, plan["seeds"][system])
        for field, value in calc.items():
            np.testing.assert_allclose(value, float(expected[system][field]), atol=4e-12, rtol=1e-11,
                                       err_msg=f"{system} {field}")
        primary = next(row for row in benchmarks if (row["role"], row["pde"], row["method"]) == ("locked_nominal", system, "P"))
        np.testing.assert_allclose(calc["P_mean_cost"], float(primary["mean_cost"]), atol=1e-12, rtol=1e-12)
        results[system] = calc
    result = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
