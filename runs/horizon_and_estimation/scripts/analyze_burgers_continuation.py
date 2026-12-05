"""Verify matched Burgers trajectories, continuation checks and causal-filter cost contrasts."""
import argparse
import json
from pathlib import Path

import numpy as np

from burgers_continuation import configurations
from heldout_observer import sha,save_json
from paired_costs import paired


def selection_profile(actions,classes):
    if classes.shape!=actions.shape[:2] or actions.shape[1:]!=(200,2):
        raise ValueError("Invalid recorded decisions")
    if not np.isin(classes,range(5)).all() or np.max(np.abs(actions))>1.000001:
        raise ValueError("Invalid selected action or action class")
    last=np.concatenate((np.zeros_like(actions[:,:1]),actions[:,:-1]),axis=1)
    if np.max(abs(actions-last))>.150001:raise ValueError("Slew envelope exceeded")
    rows={}
    for name,period in (("first_twenty",slice(0,20)),("remaining",slice(20,None))):
        observed=classes[:,period];counts=np.bincount(observed.ravel(),minlength=5)
        rows[name]=dict(decisions=int(observed.size),choice_fraction=dict(zip(
          ("offset","hold","feedback_command","feedback_plan","carried_plan"),(counts/observed.size).tolist())),
          fraction_at_box_limit=float(np.any(np.abs(actions[:,period])>=1-1e-7,axis=2).mean()))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("archive",type=Path);parser.add_argument("run",type=Path)
    parser.add_argument("--verify-available",action="store_true",help="Check committed trajectories without writing full-study estimates")
    args=parser.parse_args();arch=args.archive.resolve();r=args.run.resolve();folder=r/"results/burgers_continuation"
    basepath=arch/"results/factorial_records/burgers/B0_archived.npz"
    with np.load(basepath,allow_pickle=False) as b:
        ix=np.argsort(b["parent_id"].astype(str));ids=b["parent_id"][ix].astype(str);base=b["episode_control_cost"][ix]
    if len(ids)!=128 or len(set(ids))!=128:raise ValueError("Incomplete development archive")
    draws=np.random.default_rng(2026120379).integers(0,len(ids),(10000,len(ids)))
    summaries={};costs={};sources={};exact_mask=None;anchor=None
    for pred,scale,rem,h in configurations():
        ident="_".join(map(str,(pred,scale,rem,h)));f=folder/(ident+".npz");receipt=f.with_suffix(".json")
        if args.verify_available and not receipt.is_file():
            continue
        m=json.loads(receipt.read_text())
        ident_record=m["identity"]
        if (ident_record["condition"]!=[pred,scale,rem,h] or ident_record["smoke"] or ident_record["subjects"]!=128
            or ident_record["episode_end"]!=200 or m["result_sha256"]!=sha(f) or "H200" not in m["device"]):
            raise ValueError(f)
        sources[ident]=dict(raw=sha(f),receipt=sha(f.with_suffix(".json")))
        with np.load(f,allow_pickle=False) as z:
            if not np.array_equal(z["parent_id"].astype(str),ids):raise ValueError("Misaligned parent IDs")
            exact=z["no_pulse"];cost=z["cost"];step=z["step_cost"];components=z["components"]
            if exact_mask is None:exact_mask=exact
            if not np.array_equal(exact_mask,exact):raise ValueError("Inconsistent no-pulse stratum")
            if not (np.allclose(step.sum(1),cost,rtol=1e-11,atol=1e-13) and np.allclose(components.sum(1),cost,rtol=1e-11,atol=1e-13)):
                raise ValueError("Trajectory-cost accounting failed")
            costs[(pred,scale,rem,h)]=cost
            row=dict(predictor=pred,scale=scale,remedy=rem,horizon=h,excess_vs_original_B0=paired(cost,base,base,draws),
                     mean_components=components.mean(0).tolist(),decision_profile=selection_profile(z["actions"],z["action_class"]),
                     seconds=m["seconds"])
            if scale=="realized" or pred.startswith("B0"):
                for period in row["decision_profile"].values():period.pop("choice_fraction")
            if pred=="B0-true":anchor=cost
            if pred.endswith(("filter","filter16")) or pred=="RS-learned":
                e=z["state_error_and_energy"]
                row["reconstruction_nrmse"]=float(np.sqrt(e[:,0].sum()/e[:,1].sum()))
            score=z["selected_score"]
            if np.isfinite(score).all():
                residual=np.concatenate((score[:,1:],np.zeros((len(ids),1))),axis=1)-score+step
                violation=residual>1e-9*abs(score)
                row["decisions_above_rollout_tolerance"]=dict(all=int(violation.sum()),no_pulse=int(violation[exact].sum()))
                if pred=="RS-true" and rem!="none":
                    parity=z["initial_openloop_relative_error"]
                    if not np.isfinite(parity).all() or np.max(parity)>1.e-9:
                        raise ValueError("Open-loop reference mismatch")
                    row["max_initial_openloop_relative_error"]=float(np.max(parity))
                if pred=="RS-true" and scale=="normalized" and rem=="remainder":
                    if anchor is None or violation[exact].any() or np.any(cost[exact]>anchor[exact]*(1+1.e-6)):
                        raise ValueError("Exact-stratum rollout check failed")
                    row["exact_stratum_verified"]=int(exact.sum())
            summaries[ident]=row
    if args.verify_available:
        if exact_mask is None:
            raise ValueError("No committed Burgers conditions available")
        exact_horizons=sorted(row["horizon"] for row in summaries.values() if "exact_stratum_verified" in row)
        print(f"Verified {len(summaries)}/{len(configurations())} committed conditions, {len(ids)} parents each. "
              f"Exact-model rollout checks passed for {int(exact_mask.sum())} unforced parents at horizons {exact_horizons}.")
        return
    tests={}
    for horizon in (4,8,16):
        for pred in ("RS-learned","RS-true"):
            for ending in ("none","continuation","remainder"):
                for label,left,right in (
                    ("normalized_minus_original",(pred,"normalized",ending,horizon),(pred,"original",ending,horizon)),
                    ("with_minus_without_continuation",(pred,"normalized",ending,horizon),(pred,"normalized","none",horizon))):
                    key=f"{pred}_{ending}_h{horizon}_{label}"
                    tests[key]=paired(costs[left],costs[right],base,draws)
                if ending!="none":
                    key=f"{pred}_{ending}_h{horizon}_original_with_minus_without_continuation"
                    tests[key]=paired(costs[pred,"original",ending,horizon],costs[pred,"original","none",horizon],base,draws)
    control={}
    learned=costs["RS-learned","normalized","none",8];truth=costs["RS-true","normalized","none",8]
    for label in ("RS-filter","RS-filter16"):
        filt=costs[label,"normalized","none",8]
        improvement=paired(learned,filt,base,draws);state_gap=paired(learned,truth,base,draws)
        feedback=costs[label.replace("RS-","B0-"),"normalized","none",8]
        control[label]=dict(learned_minus_filter=improvement,learned_minus_true=state_gap,
            filter_feedback_minus_observed_feedback=paired(feedback,costs["B0","realized","none",8],base,draws),
            covers_half_of_positive_gap=(state_gap["pp"]>0 and improvement["pp"]>=.5*state_gap["pp"] and improvement["ci95"][0]>0))
    result=dict(parents=128,no_pulse=int(exact_mask.sum()),full_grid=256,original_B0_mean=float(base.mean()),conditions=summaries,
          contrasts=tests,filter_control=control,source_files=sources,archived_B0_sha256=sha(basepath),analysis_sha256=sha(__file__),
          information="Plans have the current zero goal and do not anticipate the disturbance pulse.")
    save_json(r/"analysis/burgers_continuation_readout.json",result)
    print(len(summaries),"conditions",int(exact_mask.sum()),"unforced parents")


if __name__=="__main__":
    main()
