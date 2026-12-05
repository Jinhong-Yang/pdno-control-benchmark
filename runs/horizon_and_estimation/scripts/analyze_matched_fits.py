"""Aggregate matched development controls and select the Burgers forecaster before confirmation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from heldout_observer import save_json, sha
from paired_costs import paired


def read_rows(folder, key):
    with np.load(folder, allow_pickle=False) as values:
        order = np.argsort(values["parent_id"].astype(str), kind="stable")
        return values["parent_id"][order].astype(str), values[key][order]


def inspect(archive, run, system, source="fitted_development"):
    ids, original = read_rows(archive / "results/factorial_records" / system / "B0_archived.npz", "episode_control_cost")
    if len(set(ids)) != 128:
        raise ValueError("Expected all development parents")
    base = run / "results" / source / system
    arms = defaultdict(dict)
    sources = {}
    for meta in sorted(base.glob("*.json")):
        m = json.loads(meta.read_text()); f = meta.with_suffix(".npz")
        if sha(f) != m["result_sha256"]:
            raise ValueError(f)
        ident = m["identity"]; cell = ident["cell"]
        if cell["scale"] != "normalized" or cell["H"] != 8 or cell["ending"] != "none":
            raise ValueError(cell)
        parents, costs = read_rows(f, "episode_cost")
        if not np.array_equal(parents, ids) or not np.all(np.isfinite(costs)):
            raise ValueError("Incomplete or mismatched parent outcomes")
        key = (ident["family"], cell["kind"], cell["K"])
        seed = int(ident["seed"])
        if seed in arms[key]:
            raise ValueError((key, seed))
        arms[key][seed] = costs
        sources[meta.stem] = dict(receipt=sha(meta), result=sha(f), checkpoint=ident["checkpoint_sha256"])
    means = {k: np.mean([vals[s] for s in (11, 23, 37)], axis=0)
             for k, vals in arms.items() if set(vals) == {11, 23, 37}}
    draws = np.random.default_rng(2026120360 + int(system == "heat")).integers(0, len(ids), (10000,len(ids)))
    effects = []
    for (family, method, count), costs in sorted(means.items()):
        base_label = "data_only" if family.startswith(("residual", "balance")) else "original"
        row = dict(family=family, method=method, K=count, mean_episode_cost=float(costs.mean()),
                   excess_vs_original_B0=paired(costs, original, original, draws))
        if (base_label, method, count) in means:
            row["minus_" + base_label] = paired(costs, means[base_label, method, count], original, draws)
        effects.append(row)
    comparison = ("original", "adaptive", "normalized_fit")
    choice = None
    if system == "burgers" and all((v, "P", 10) in means for v in comparison):
        costs = {v:float(means[v, "P", 10].mean()) for v in comparison}
        best = min(comparison, key=lambda f: costs[f])
        choice = dict(selected=best, candidate_mean_costs=costs, parents=128, seeds=[11,23,37],
                      rule="Minimum aggregate mean normalized K=10 H=8 development cost, ties in the listed order.",
                      sources={f"{fam}_P_s{s}_k10":sources[f"{fam}_P_s{s}_k10"] for fam in comparison for s in (11,23,37)})
    return dict(system=system, arms_observed=len(sources), complete_seed_groups=len(means), effects=effects,
                sources=sources, burgers_choice=choice)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("system",choices=("heat","burgers"))
    ap.add_argument("--selection",action="store_true");a=ap.parse_args()
    if a.selection and a.system!="burgers":ap.error("The selection comparison is defined on Burgers")
    data=inspect(a.archive,a.run,a.system,"fitted_selection_cpu" if a.selection else "fitted_development")
    out=a.run / "analysis" / (a.system + ("_selection.json" if a.selection else "_matched_fits.json"))
    save_json(out,data)
    print(a.system, data["arms_observed"], data["complete_seed_groups"], data["burgers_choice"] and data["burgers_choice"]["selected"])


if __name__=="__main__":
    main()
