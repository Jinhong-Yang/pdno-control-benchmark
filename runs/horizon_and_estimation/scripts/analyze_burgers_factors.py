"""Recompute viscosity and horizon effects from Burgers actions and paired episode costs."""
import argparse
import json
from pathlib import Path

import numpy as np

from heldout_observer import save_json, sha
from paired_costs import paired


ARMS = ("original_none","normalized_none","original_continuation","normalized_continuation")
CONTRASTS = {
    "normalized_minus_original": ("normalized_none","original_none"),
    "normalized_minus_original_with_tail": ("normalized_continuation","original_continuation"),
    "continuation_minus_truncated": ("normalized_continuation","normalized_none"),
    "continuation_minus_truncated_original": ("original_continuation","original_none"),
}
CLASS_NAMES = ("offset","hold","B0_command","feedback","remainder")


def compare_interval(check, original):
    for key in ("pp","ci95","ci95_joint_B0"):
        np.testing.assert_allclose(check[key],original[key],rtol=1e-11,atol=1e-12)


def verify_cell(file, low_digest, draws, seen):
    meta=json.loads(file.with_suffix(".json").read_text())
    identity=meta["identity"]
    nu,h=identity["nu"],identity["horizon"]
    if (nu not in (.005,.01,.02,.04) or h not in (4,8,16) or identity["n"]!=64
            or identity["role"]!="dedicated development" or "H200" not in meta["device"]
            or sha(file)!=meta["sha256"] or file.stem!=f"nu{nu:.3f}_h{h}".replace(".","p")):
        raise ValueError(f"Invalid Burgers cell receipt for {file.name}")
    low=identity["low_viscosity_readout_sha256"]
    if low!=(low_digest if nu==.005 else None):
        raise ValueError("Low-viscosity inputs used another refinement result")
    with np.load(file,allow_pickle=False) as z:
        ids=z["parent_id"].astype(str)
        expected=[f"pdno-burgers-factor-development:nu{nu:.3f}:h{h}:parent{i:03d}" for i in range(64)]
        if list(ids)!=expected or seen.intersection(ids) or not np.all(z["nu"]==nu):
            raise ValueError(f"Reused or unexpected parent or viscosity in {file.name}")
        if z["initial"].shape!=(64,256) or not np.isfinite(z["initial"]).all():
            raise ValueError("Invalid development starting fields")
        seen.update(ids)
        base=z["B0_none_cost"]
        cost={};profiles={}
        for arm in ("B0_none",*ARMS):
            act,classes=z[arm+"_actions"],z[arm+"_action_class"]
            comp=z[arm+"_components"]
            cost[arm]=z[arm+"_cost"]
            if (cost[arm].shape!=(64,) or comp.shape!=(64,4) or not np.isfinite(comp).all()
                    or act.shape!=(64,200,2) or classes.shape!=(64,200) or not np.isin(classes,(0,1,2)).all()
                    or not np.isfinite(act).all() or np.max(np.abs(act))>1.000001
                    or np.max(np.abs(np.diff(act,axis=1,prepend=np.zeros_like(act[:,:1]))))>.150001):
                raise ValueError(f"Invalid cost or input trajectory for {file.name}/{arm}")
            np.testing.assert_allclose(cost[arm],comp.sum(1),rtol=1e-11,atol=1e-13)
            if arm=="B0_none":
                continue
            profile=dict(excess=paired(cost[arm],base,base,draws),mean_components=comp.mean(0).tolist(),
                         input_bound_fraction=float(np.any(np.abs(act)>=1-1e-7,axis=2).mean()),
                         selected_fraction_by_class={name:float((classes==i).mean()) for i,name in enumerate(CLASS_NAMES)})
            if arm.endswith("_continuation"):
                err=z[arm+"_initial_openloop_relative_error"]
                if not np.isfinite(err).all() or err.max()>1e-9:
                    raise ValueError("Full-state continuation failed the open-loop replay")
            profiles[arm]=profile
        row={key:paired(cost[left],cost[right],base,draws) for key,(left,right) in CONTRASTS.items()}
        row.update(nu=nu,horizon=h,r=h*.02*nu*(2*np.pi)**2,base_cost=float(base.mean()),
                   per_arm=profiles,parents=len(ids),sha256=meta["sha256"])
    return row,identity["source_sha256"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--verify-available",action="store_true")
    args=parser.parse_args()
    run=args.run.resolve()
    folder=run/"results/burgers_factorial"
    low_file=run/"results/low_viscosity/summary.json"
    low_digest=sha(low_file) if low_file.is_file() else None
    index=run.parents[1]/"STUDY_RECORDS.json"
    if index.is_file() and low_digest is not None:
        entry=json.loads(index.read_text())["records"][low_file.relative_to(run.parents[1]).as_posix()]
        if entry["sha256"]!=low_digest:
            raise ValueError("Distributed grid refinement record has changed")
        low_digest=entry["original_sha256"]
    draws=np.random.default_rng(2026120353).integers(0,64,(10000,64))
    seen=set();rows=[];source=None
    for receipt in sorted(folder.glob("nu*_h*.json")):
        row,identity=verify_cell(receipt.with_suffix(".npz"),low_digest,draws,seen)
        if source is None:
            source=identity
        if source!=identity:
            raise ValueError("Different solver sources within the viscosity study")
        rows.append(row)
    if not rows:
        raise ValueError("No committed Burgers factor cells")
    if args.verify_available:
        print(f"Verified {len(rows)}/12 cells and {len(seen)} disjoint parents")
        return
    summary=folder/"summary.json"
    original=json.loads(summary.read_text())
    rows.sort(key=lambda row:(row["nu"],row["horizon"]))
    cells={(row["nu"],row["horizon"]):row for row in original["cells"]}
    required={(nu,h) for nu in (.005,.01,.02,.04) for h in (4,8,16)}
    if (len(seen)!=768 or len(rows)!=12 or len(original["cells"])!=12 or set(cells)!=required
            or original["parents"]!=len(seen) or original["draws"]!=len(draws)):
        raise ValueError("Incomplete Burgers viscosity and horizon study")
    for row in rows:
        ref=cells[row["nu"],row["horizon"]]
        if row["sha256"]!=ref["sha256"]:
            raise ValueError("Different archive used for remote summary")
        np.testing.assert_allclose([row["r"],row["base_cost"]],[ref["r"],ref["base_cost"]],rtol=1e-12)
        for key in CONTRASTS:
            compare_interval(row[key],ref[key])
        for arm,out in row["per_arm"].items():
            measured=ref["per_arm"][arm]
            compare_interval(out["excess"],measured["excess"])
            np.testing.assert_allclose(out["input_bound_fraction"],measured["input_bound_fraction"],atol=1e-12)
            for key,value in out["selected_fraction_by_class"].items():
                np.testing.assert_allclose(value,measured["selected_fraction_by_class"][key],atol=1e-12)
    below=sum(row["normalized_minus_original"]["ci95"][1]<0 for row in rows)
    grid=json.loads(low_file.read_text())
    if not index.is_file() and ("refinement_passed" not in original or "both_tolerances_met" not in grid):
        raise ValueError("Missing numerical refinement check")
    if (below!=original["n_cells_negative_upper95"] or original["fraction"]!=below/12
            or original.get("refinement_passed")!=grid.get("both_tolerances_met")):
        raise ValueError("Mismatch in the reported negative-cell fraction or refinement outcome")
    result=dict(parents=len(seen),cells=rows,n_cells_negative_upper95=below,fraction=below/12,draws=len(draws),
                device="NVIDIA H200 NVL",summary_sha256=sha(summary),analysis_sha256=sha(__file__),
                source_sha256=source,refinement_passed=original.get("refinement_passed"))
    save_json(run/"analysis/burgers_factor_readout.json",result)
    print(f"Recomputed 96 paired estimates in 12 cells, {below} below zero and {len(seen)} disjoint parents")


if __name__=="__main__":
    main()

