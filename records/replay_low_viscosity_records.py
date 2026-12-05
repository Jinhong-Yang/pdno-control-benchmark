"""Recalculate the low-viscosity grid sensitivities directly from saved costs and candidate scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def material(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
            raise ValueError(f"Changed refinement array {path.name}")
    with np.load(path,allow_pickle=False) as arrays:
        return {k:arrays[k] for k in arrays.files}


def decisions(commands, finest, coarse):
    flags, agrees = [], []
    for actions,ref,this in zip(commands,finest,coarse):
        first = {}
        for j,action in enumerate(actions):
            first.setdefault(tuple(action),j)
        unique = list(first.values())
        ordered = sorted(unique,key=lambda j:ref[j])
        best, second = ordered[:2]
        flags.append(ref[second]-ref[best]>=1e-6*abs(ref[best]))
        agrees.append(best==min(unique,key=lambda j:this[j]))
    return np.asarray(flags),np.asarray(agrees)


def replay_h200(folder):
    summary,plan=read(folder/"summary.json"),read(folder/"design.json")
    fingerprint=plan["design_sha256"]
    ids,nu=np.asarray(plan["ids"]),np.asarray(plan["assigned_nu"])
    if (summary["design_sha256"]!=fingerprint or len(set(ids))!=16 or nu.shape!=(16,) or
            list(plan["snapshots"])!=[0,50,100,150] or np.sum(nu==.005)!=8 or np.sum(nu==.008)!=8):
        raise ValueError("Unexpected H200 spatial refinement population or timing")
    masks={"both":np.ones(16,bool),"0.005":nu==.005,"0.008":nu==.008}
    checked={}
    def saved(name):
        raw=material(folder/name,summary["results_sha256"][name])
        if str(raw["design_sha256"])!=fingerprint:
            raise ValueError(name)
        checked[name]=summary["results_sha256"][name]
        return raw

    arms=["B0_aligned","RS_original","RS_aligned"]+[f"P_{mode}_{seed}" for mode in ("original","aligned") for seed in (11,23,37)]
    costs=[]
    for points in (256,512,1024):
        raw=saved(f"fixed_actions_plant{points}.npz")
        np.testing.assert_array_equal(raw["parent_id"],ids)
        if raw["arm"].tolist()!=arms or raw["components"].shape!=(len(arms),16,4) or not np.isfinite(raw["components"]).all():
            raise ValueError(f"Unexpected fixed-action replay at {points} points")
        values=dict(zip(arms,raw["components"].sum(-1)))
        denominator=values["B0_aligned"]
        if not np.all(denominator>0):
            raise ValueError("Invalid same-grid feedback denominator")
        for kind in ("RS","P"):
            for mode in ("original","aligned"):
                key=kind+"_"+mode
                selected=values[key] if kind=="RS" else np.mean([values[f"{key}_{seed}"] for seed in (11,23,37)],axis=0)
                for label,use in masks.items():
                    value=float(100*(selected[use]-denominator[use]).mean()/denominator[use].mean())
                    np.testing.assert_allclose(value,summary["excess_cost_by_grid"][str(points)][key][label],rtol=0,atol=1e-12)
                    costs.append(dict(predictor=kind,score=mode,plant=points,viscosity=label,excess_pp=value))
    finest={(c["predictor"],c["score"],c["viscosity"]):c["excess_pp"] for c in costs if c["plant"]==1024}
    change=max(abs(c["excess_pp"]-finest[c["predictor"],c["score"],c["viscosity"]]) for c in costs)
    np.testing.assert_allclose(change,summary["max_absolute_cost_change_pp"],atol=1e-13,rtol=0)

    fields=("predictor","plant","k","score_grid","score","viscosity")
    reported={tuple(row[k] for k in fields):row for row in summary["rankings"]}
    if len(reported)!=432 or len(summary["rankings"])!=432:
        raise ValueError("Incomplete H200 ranking grid")
    distinct={};seen=set()
    for count in (10,50):
        bank=saved(f"snapshot_ranking_k{count}.npz")
        np.testing.assert_array_equal(bank["parent_id"],np.tile(ids,4))
        np.testing.assert_array_equal(bank["tick"],np.repeat(plan["snapshots"],len(ids)))
        commands=bank["commands"]
        if commands.shape!=(64,count,2) or not np.isfinite(commands).all():
            raise ValueError("Invalid common-snapshot commands")
        for kind in ("RS","P11","P23","P37"):
            fine=bank["RS_t1024_s512" if kind=="RS" else kind+"_s512"]
            # P observes the common feedback trajectory; its scores are repeated under three plant labels in the recorder.
            for grid in ((256,512,1024) if kind=="RS" else (0,)):
                for score_grid in (128,256,512):
                    candidate=bank[f"RS_t{grid}_s{score_grid}" if kind=="RS" else f"{kind}_s{score_grid}"]
                    if fine.shape!=(2,64,count) or candidate.shape!=fine.shape or not np.isfinite([fine,candidate]).all():
                        raise ValueError("Invalid H200 score vectors")
                    for i,mode in enumerate(("original","aligned")):
                        flags,same=decisions(commands,fine[i],candidate[i])
                        for label,mask in masks.items():
                            use=np.tile(mask,4);eligible=flags&use
                            n,agree=int(eligible.sum()),int(same[eligible].sum())
                            fraction=agree/n if n else None
                            for plant_label in ((grid,) if kind=="RS" else (256,512,1024)):
                                key=(kind,plant_label,count,score_grid,mode,label);row=reported[key];seen.add(key)
                                if (n,agree,fraction,float(same[use].mean()))!=(row["non_near_ties"],row["agreements"],row["agreement"],row["all_agreement"]):
                                    raise ValueError(key)
                            name="RS-true" if kind=="RS" else kind
                            score="normalized" if mode=="aligned" else mode
                            unique=(name,grid,count,score_grid,score,label)
                            distinct[unique]=dict(predictor=name,plant=grid,candidates=count,scoring_grid=score_grid,score=score,
                                viscosity=label,requests=int(use.sum()),all_matched=int(same[use].sum()),non_near_ties=n,matched=agree,agreement=fraction)
    if seen!=reported.keys() or len(distinct)!=216:
        raise ValueError("Missing H200 score comparisons")
    worst=min(c["agreement"] for c in distinct.values() if c["viscosity"]=="both" and c["agreement"] is not None)
    np.testing.assert_allclose(worst,summary["min_pooled_non_tie_agreement"],atol=0,rtol=0)
    return dict(parents=16,snapshots=64,maximum_excess_change_pp=change,minimum_pooled_agreement=worst,
                device=summary["device"],design_sha256=fingerprint,checked_inputs=checked,reported_ranking_rows=len(seen),
                costs=costs,rankings=list(distinct.values()))


def replay(folder):
    base = read(folder/"summary.json")
    full = folder/"full"
    ref = read(full/"summary.json")
    ids = np.asarray(base["plan"]["ids"])
    nu = np.asarray(base["plan"]["assigned_viscosity"])
    if len(set(ids))!=16 or np.sum(nu==.005)!=8 or np.sum(nu==.008)!=8:
        raise ValueError("The two matched eight-scenario viscosity groups are required")
    masks = {"both":np.ones(16,bool), "0.005":nu==.005, "0.008":nu==.008}
    def saved(path):
        report = base if path.parent==folder else ref
        return material(path,report["result_sha256"][path.name])
    costs = []
    for points in (256,512,1024):
        b = saved(folder/f"fixed_actions_{points}.npz")
        np.testing.assert_array_equal(b["parent_id"],ids)
        denom = b["components"].sum(1)
        if not np.all(denom>0):
            raise ValueError("Invalid original feedback denominator")
        for kind in ("RS","P"):
            for mode in ("original","aligned"):
                arms = []
                for seed in ((None,) if kind=="RS" else (11,23,37)):
                    raw = saved(full/f"fixed_{kind}_{mode}_{seed}_{points}.npz")
                    np.testing.assert_array_equal(raw["parent_id"],ids)
                    arms.append(raw["components"].sum(1))
                delta = np.mean(arms,axis=0)-denom
                for label,mask in masks.items():
                    pp = float(100*delta[mask].mean()/denom[mask].mean())
                    np.testing.assert_allclose(pp,ref["excess_cost_by_grid"][str(points)][f"{kind}_{mode}"][label],rtol=0,atol=1e-12)
                    costs.append(dict(predictor=kind,score=mode,plant=points,viscosity=label,excess_pp=pp))
    fine = {(v["predictor"],v["score"],v["viscosity"]):v["excess_pp"] for v in costs if v["plant"]==1024}
    biggest = max(abs(v["excess_pp"]-fine[v["predictor"],v["score"],v["viscosity"]]) for v in costs)
    np.testing.assert_allclose(biggest,ref["max_absolute_cost_change_pp"],atol=1e-13,rtol=0)
    expected = {(f"P{v['seed']}" if "seed" in v else "RS-true",v.get("plant",0),v["K"],v["score_grid"],v["scale"],v["viscosity"]):v
                for v in ref["rankings"]}
    ranks = []
    for count in (10,50):
        fitted = saved(folder/f"fitted_scores_{count}.npz")
        reference = {n:saved(full/f"reference_scores_{n}_{count}.npz") for n in (256,512,1024)}
        for item in (fitted,*reference.values()):
            np.testing.assert_array_equal(item["parent_id"],np.tile(ids,4))
            np.testing.assert_array_equal(item["tick"],np.repeat([0,50,100,150],16))
            np.testing.assert_array_equal(item["commands"],fitted["commands"])
        cases = [(f"P{s}",0,m,fitted[f"P{s}_s512"],fitted[f"P{s}_s{m}"]) for s in (11,23,37) for m in (128,256,512)]
        cases.extend(("RS-true",n,m,reference[1024]["s512"],bank[f"s{m}"]) for n,bank in reference.items() for m in (128,256,512))
        for kind,n,m,finest,this in cases:
            for j,scale in enumerate(("original","normalized")):
                flags,agree = decisions(fitted["commands"],finest[j],this[j])
                for label,mask in masks.items():
                    use=np.tile(mask,4)
                    non_tie=flags&use
                    eligible,matched=int(non_tie.sum()),int(agree[non_tie].sum())
                    row=expected[kind,n,count,m,scale,label]
                    if (eligible,matched)!=(row["non_near_ties"],row["agreements"]):
                        raise ValueError((kind,n,count,m,scale,label))
                    fraction=matched/eligible if eligible else None
                    if fraction!=row["agreement"] or float(np.mean(agree[use]))!=row["all_agreement"]:
                        raise ValueError("Reported ranking fraction changed")
                    ranks.append(dict(predictor=kind,plant=n,candidates=count,scoring_grid=m,score=scale,viscosity=label,
                                      requests=int(use.sum()),all_matched=int(agree[use].sum()),
                                      non_near_ties=eligible,matched=matched,agreement=fraction))
    if len(ranks)!=len(expected) or len(ranks)!=216:
        raise ValueError("Missing low-viscosity ranking comparisons")
    worst=min(v["agreement"] for v in ranks if v["viscosity"]=="both" and v["agreement"] is not None)
    np.testing.assert_allclose(worst,ref["minimum_pooled_non_tie_agreement"],atol=0,rtol=0)
    return dict(parents=len(ids),snapshots=64,maximum_excess_change_pp=biggest,minimum_pooled_agreement=worst,
                costs=costs,rankings=ranks)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("records",type=Path)
    ap.add_argument("--output",type=Path,help="Save all recomputed estimates and rankings")
    args=ap.parse_args()
    result=replay_h200(args.records) if (args.records/"snapshot_ranking_k10.npz").exists() else replay(args.records)
    if args.output:
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"{len(result['costs'])} costs and {len(result['rankings'])} ranking cells reproduced from the numerical arrays.")
    print("Maximum excess change (pp)",result["maximum_excess_change_pp"],"Minimum non-near-tie agreement",result["minimum_pooled_agreement"])
