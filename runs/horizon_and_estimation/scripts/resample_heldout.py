"""Crossed fit/scenario resampling of the archived nominal held-out contrasts."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def resample(a, b, base, seed, same_fits):
    n = len(base)
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in ("conditional", "matched", "independent", "joint")}
    for _ in range(40):
        indices = rng.integers(n, size=(250, n))
        ia = rng.integers(len(a), size=(250, len(a)))
        ib = rng.integers(len(b), size=(250, len(b)))
        left = a[ia[:, :, None], indices[:, None, :]].mean(axis=(1, 2))
        right = b[ib[:, :, None], indices[:, None, :]].mean(axis=(1, 2))
        paired_right = b[ia[:, :, None], indices[:, None, :]].mean(axis=(1, 2)) if len(a) == len(b) else right
        matched = left - paired_right
        independent = left - right
        primary = matched if same_fits else independent
        draws["conditional"].append(100 * (a.mean(axis=0) - b.mean(axis=0))[indices].mean(axis=1) / base.mean())
        draws["matched"].append(100 * matched / base.mean())
        draws["independent"].append(100 * independent / base.mean())
        draws["joint"].append(100 * primary / base[indices].mean(axis=1))
    bounds = {key: interval(np.concatenate(arr)) for key, arr in draws.items()}
    return {"estimate_pp": float(100 * (a.mean() - b.mean()) / base.mean()),
            "ci95_crossed": bounds["matched" if same_fits else "independent"],
            "ci95_fixed_fits": bounds["conditional"], "ci95_joint_denominator": bounds["joint"],
            "ci95_matched_seed": bounds["matched"], "ci95_independent_fits": bounds["independent"],
            "fit_resampling": "same fitted models paired" if same_fits else "independent across arms",
            "fits_left": len(a), "fits_right": len(b), "parents": n, "bootstrap_draws": 10000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    spec_path = args.archive / "config" / "heldout_execution.json"
    original_path = args.archive / "results" / "heldout_analysis" / "RESULT.json"
    spec = json.loads(spec_path.read_text())
    original = {(v["pde"], v["contrast"]): v["pp"] for v in json.loads(original_path.read_text())["contrasts"]
                if v["primary"]}
    hashes = {str(p.relative_to(args.archive)): file_sha(p) for p in (spec_path, original_path)}
    groups, rows = {}, []
    for job in spec["jobs"] + spec["aliases"]:
        cell = job.get("cell", job.get("alias_cell"))
        if cell["role_label"] != "locked_nominal":
            continue
        family = cell["family_label"]
        if family not in ("selected_new_P", "selected_new_B4", "original_P", "original_B4", "B0_original", "B0_tuned"):
            continue
        ident = job.get("existing_cell_id", cell["id"])
        path = args.archive / "results" / "heldout_records" / cell["pde"] / (ident + ".npz")
        hashes[str(path.relative_to(args.archive))] = file_sha(path)
        with np.load(path, allow_pickle=False) as z:
            order = np.argsort(z["parent_id"].astype(str))
            ids = z["parent_id"][order].astype(str)
            costs = z["episode_control_cost"][order]
        assert ids.size == np.unique(ids).size == 256 and np.isfinite(costs).all()
        key = cell["pde"], family, cell["design_label"]
        groups.setdefault(key, []).append((cell["seed"] or 0, ids, costs, ident))
    for pde in ("burgers", "heat"):
        _, ids, base, _ = groups[pde, "B0_original", "single"][0]
        for method in ("P", "B4"):
            source, selected = "original_" + method, "selected_new_" + method
            pairs = [("design_effect", (source, "selected"), (source, "baseline"), True),
                     ("training_effect", (selected, "selected"), (source, "selected"), False),
                     ("selected_vs_tuned_B0", (selected, "selected"), ("B0_tuned", "single"), False)]
            for label, first, second, shared in pairs:
                lhs, rhs = [sorted(groups[(pde,) + k], key=lambda v: v[0]) for k in (first, second)]
                assert all(np.array_equal(row[1], ids) for row in lhs + rhs)
                assert [v[0] for v in lhs] == [11, 23, 37]
                assert [v[0] for v in rhs] == ([0] if second[0] == "B0_tuned" else [11, 23, 37])
                a, b = [np.stack([v[2] for v in arm]) for arm in (lhs, rhs)]
                seed = 2026120300 + len(rows)
                row = resample(a, b, base, seed, shared)
                name = method + "_" + label
                assert abs(row["estimate_pp"] - original[pde, name]) < 1.e-10
                if [v[3] for v in lhs] == [v[3] for v in rhs]:
                    assert row["ci95_crossed"] == [0., 0.]
                rows.append({"pde": pde, "contrast": name, "rng_seed": seed, **row})
    assert len(rows) == len(original) == 12
    result = {"cohort": "previously evaluated nominal held-out set", "seconds": time.perf_counter() - start,
              "replicates_per_contrast": 10000, "max_original_point_discrepancy_pp":
              max(abs(v["estimate_pp"] - original[v["pde"], v["contrast"]]) for v in rows),
              "estimator": "Paired scenarios, original B0 fixed denominator; globally resample fits inside each arm. "
              "For a design contrast the same fitted models are paired. A single deterministic arm is kept fixed.",
              "sources_sha256": hashes, "script_sha256": file_sha(Path(__file__)), "contrasts": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
    for row in rows:
        print(row["pde"], row["contrast"], "%.3f" % row["estimate_pp"], [round(v, 3) for v in row["ci95_crossed"]])


if __name__ == "__main__":
    main()
