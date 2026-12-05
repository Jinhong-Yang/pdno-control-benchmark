"""Recompute paired episode-cost contrasts from a self-contained directory of saved scenario records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay(directory):
    study = json.loads((directory / "comparisons.json").read_text(encoding="utf-8"))
    total = 0
    report = {}
    for name, entry in study["populations"].items():
        file = directory / entry["file"]
        if file.parent != directory or digest(file) != entry["sha256"]:
            raise ValueError(f"Damaged or missing record for {name}")
        with np.load(file, allow_pickle=False) as records:
            parents = records["parent_id"].astype(str)
            n = entry["parents"]
            if len(parents) != n or len(set(parents)) != n:
                raise ValueError(f"Unexpected scenario count in {name}")
            costs = {}
            for policy, keys in entry["policies"].items():
                values = np.stack([records[k].astype(np.float64) for k in keys])
                if values.shape != (len(keys), n) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid episode costs for {name}/{policy}")
                costs[policy] = values.mean(axis=0)
        base = costs[entry["denominator"]]
        if np.any(base <= 0):
            raise ValueError(f"Invalid feedback denominator in {name}")
        scale = base.mean()
        rng = np.random.default_rng(entry["sampling_seed"])
        samples = rng.integers(0, n, (study["paired_bootstrap_draws"], n))
        joint_scale = base[samples].mean(axis=1)
        reported = []
        for contrast in entry["contrasts"]:
            left, right = contrast["left"], contrast["right"]
            if "matched_baselines" in contrast:
                a, b = contrast["matched_baselines"]
                change = 100 * ((costs[left] - costs[a]) - (costs[right] - costs[b]))
            else:
                change = 100 * (costs[left] - costs[right])
            resampled = change[samples].mean(axis=1)
            row = dict(left=left, right=right, pp=float(change.mean()/scale),
                       ci95=np.quantile(resampled/scale, [.025, .975]).tolist(),
                       ci95_joint_B0=np.quantile(resampled/joint_scale, [.025, .975]).tolist())
            if "matched_baselines" in contrast:
                row["matched_baselines"] = contrast["matched_baselines"]
            for statistic in ("pp", "ci95", "ci95_joint_B0"):
                if not np.allclose(row[statistic], contrast["reference"][statistic], rtol=1e-11, atol=1e-10):
                    raise ValueError(f"{name}/{left} minus {right}: {statistic} failed replay")
            reported.append(row)
        total += len(reported)
        report[name] = reported
    return report, total


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Folder containing comparisons.json and its paired record files.")
    cli.add_argument("--output", type=Path, help="Write the numerical contrasts as JSON.")
    args = cli.parse_args()
    report, count = replay(args.directory)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {count} paired cost contrasts in {len(report)} scenario populations.")


if __name__ == "__main__":
    main()
