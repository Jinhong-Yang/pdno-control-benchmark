"""Prespecified fresh-population inference, preserving all nominal family slots and every stratum."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from confirmation_design import STRATA,SYSTEMS,verify_freeze
from heldout_observer import sha,save_json
from paired_costs import paired,holm


def read(p):return json.loads(p.read_text(encoding="utf-8"))


def finite_results(run,role,pop,n,ids):
    base=run/"results"/("finite_mpc_confirmation_"+role)
    if not (base/"summary.json").exists():return {}
    design=read(base/"design.json");summary=read(base/"summary.json")
    if design["fingerprint"]!=summary["fingerprint"] or summary["parents"]!=ids.tolist() or pop.name not in design["sources"]:
        raise ValueError("Finite-terminal source/parent mismatch")
    if design["sources"][pop.name]!=sha(pop) or summary["maximum_relative_KKT"]>1e-6 or design["parents"]!=n:
        raise ValueError("Finite-terminal input or KKT check failed")
    values=defaultdict(list)
    for i in range(n):
        path=base/f"parent_{i:03d}.npz";rec=read(path.with_suffix(".json"))
        if rec["fingerprint"]!=design["fingerprint"] or rec["sha256"]!=sha(path):raise ValueError(path)
        with np.load(path,allow_pickle=False) as z:
            if str(z["parent_id"])!=ids[i]:raise ValueError("Parent order mismatch")
            for key in z.files:
                if key.endswith("_episode_cost"):values["finite_"+key.removesuffix("_episode_cost")].append(float(z[key]))
    return {k:np.array(v) for k,v in values.items()}


def single(group,cell,runhash,pophash,ids,system,role):
    suffix=f"_s{cell['seed']}" if "seed" in cell else "";out=group/(cell["label"]+suffix)
    p=out/"receipt.json";meta=read(p);ident=meta["identity"];end=out/"endpoint.npz"
    if (ident["policy_sha256"]!=runhash or ident["population_sha256"]!=pophash or ident["cell"]!=cell
            or ident["stratum"]!=role or ident["system"]!=system or meta["endpoint_sha256"]!=sha(end)):
        raise ValueError(p)
    with np.load(end,allow_pickle=False) as z:
        costs=z["episode_cost"];parents=z["parent_id"].astype(str)
        if not np.array_equal(ids,parents) or not np.isfinite(costs).all():raise ValueError(end)
    return costs,meta["endpoint_sha256"]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("--failures",type=Path,help="Optional keyed execution failures with a reason and immutable evidence log")
    a=ap.parse_args();run=a.run.resolve();root=a.archive.resolve().parents[1];f,spec=verify_freeze(root,run)
    locked=sha(f);popdir=run/"data/confirmation";manifest=read(popdir/"MANIFEST.json")
    if manifest["policy_sha256"]!=locked or len(manifest["rows"])!=6:raise ValueError("Unexpected confirmation inputs")
    failures=read(a.failures) if a.failures else {}
    for row in failures.values():
        log=run/row["log"]
        if not row["reason"].strip() or not log.is_file() or sha(log)!=row["sha256"]:raise ValueError("Undocumented evaluation failure")
    primary={};exploratory={};auxiliary={};endpoints=[];absolute=[];scope={};observed_failures=set()
    for m in manifest["rows"]:
        sys=m["system"];role=m["stratum"];n=m["n"];p=popdir/m["file"]
        if n!=STRATA[role] or sha(p)!=m["sha256"]:raise ValueError(p)
        with np.load(p,allow_pickle=False) as z:
            ids=z["parent_id"].astype(str)
        if len(set(ids))!=n:raise ValueError(p)
        groups=defaultdict(list);raw={};absent=set()
        for c in spec["cells"][sys]:
            label=c["label"];failure_key=f"{sys}/{role}/{label}"
            if failure_key in failures:
                observed_failures.add(failure_key);absent.add(label);continue
            val,h=single(run/"results/confirmation"/sys/role,c,locked,m["sha256"],ids,sys,role)
            groups[label].append(val);raw[label+("_s"+str(c["seed"]) if "seed" in c else "")]=h
        for label,vals in groups.items():
            expected=sum(c["label"]==label for c in spec["cells"][sys])
            if len(vals)!=expected or expected not in (1,3):raise ValueError("Incomplete seed aggregation: "+label)
        costs={k:np.mean(v,axis=0) for k,v in groups.items()}
        if sys=="heat":
            key="heat/"+role+"/finite_mpc"
            if key in failures:observed_failures.add(key)
            else:
                extra=finite_results(run,role,p,n,ids)
                if len(extra)!=36:raise ValueError("Expected 36 common-terminal MPC outcomes")
                costs.update(extra)
        else:
            chosen=spec["selected_burgers_P"]["selected"]+"_P_normalized_none_k10"
            if chosen in costs:costs["selected_P_normalized_none_k10"]=costs[chosen]
        if "B0" not in costs:raise ValueError("Original-feedback normalization unavailable")
        b0=costs["B0"];draw=np.random.default_rng(2026120371+10*SYSTEMS.index(sys)+list(STRATA).index(role)).integers(0,n,(10000,n))
        for label,vals in costs.items():
            absolute.append(dict(system=sys,stratum=role,arm=label,mean_episode_cost=float(vals.mean()),excess=paired(vals,b0,b0,draw)))
        for name,c in spec["tests"].items():
            if c["system"]!=sys:continue
            left,right=c["left"],c["right"]
            if left not in costs or right not in costs:
                missing=[v for v in (left,right) if v not in costs]
                row=dict(system=sys,stratum=role,left=left,right=right,status="no result",missing=missing,p=1.0,
                         alternative=c["alternative"],null_boundary_pp=c["margin_pp"])
            else:
                row=dict(system=sys,stratum=role,left=left,right=right,status="complete",
                         **paired(costs[left],costs[right],b0,draw,c["alternative"],c["margin_pp"]))
            if role=="locked_nominal":primary[name]=row
            else:exploratory[role+"/"+name]=row
        if sys=="burgers" and role=="locked_nominal" and all(k in costs for k in ("true_normalized_none","learned_normalized_none","filter_normalized_none")):
            gap=costs["learned_normalized_none"]-costs["true_normalized_none"];closed=costs["learned_normalized_none"]-costs["filter_normalized_none"]
            denom=gap[draw].mean(1);valid=np.abs(denom)>1.e-12
            scope["burgers_fraction_of_observer_gap_closed"] = dict(point=float(closed.mean()/gap.mean()) if abs(gap.mean())>1e-12 else None,
                  ci95=np.quantile(closed[draw].mean(1)[valid]/denom[valid],[.025,.975]).tolist() if np.all(valid) else None,
                  positive_bootstrap_denominator_fraction=float(np.mean(denom>0)),resamples=int(len(draw)))
        for name,c in spec["auxiliary_tests"].items():
            if (sys,role)!=(c["system"],c["stratum"]):continue
            left,right=c["left"],c["right"]
            if left in costs and right in costs:
                auxiliary[name]=dict(status="complete",**paired(costs[left],costs[right],b0,draw,c["alternative"],c["margin_pp"]))
            else:
                auxiliary[name]=dict(status="no result",missing=[v for v in (left,right) if v not in costs],p=1.)
            auxiliary[name].update(design=c)
        if sys=="burgers" and role=="locked_nominal":
            contrasts=[("RS_learned_minus_true","learned_normalized_none","true_normalized_none"),
                       ("RS_true_minus_tuned","true_normalized_none","B0-tuned")]
            for model in ("P","B4"):
                first="original_"+model+"_normalized_none_k10"
                contrasts.extend([(model+"_minus_learned",first,"learned_normalized_none"),(model+"_minus_tuned",first,"B0-tuned")])
            scope["burgers_matched_estimation"]={name:paired(costs[left],costs[right],b0,draw)
                    for name,left,right in contrasts if left in costs and right in costs}
        endpoints.append(dict(system=sys,stratum=role,parents=n,raw=raw,unavailable=sorted(absent)))
    if len(primary)!=14 or len(exploratory)!=28 or set(auxiliary)!=set(spec["auxiliary_tests"]) or set(failures)!=observed_failures:
        raise ValueError("Inconsistent prespecified family")
    holm(primary)
    report=dict(status="frozen confirmation evaluation complete",policy_sha256=locked,input_manifest_sha256=sha(popdir/"MANIFEST.json"),
                primary=primary,shift_and_stress=exploratory,auxiliary=auxiliary,absolute=absolute,endpoints=endpoints,derived=scope,
                execution_failures=failures,script_sha256=sha(__file__))
    dest=run/"analysis/confirmation_readout.json"
    if dest.exists():
        if read(dest)!=report:raise ValueError("An inconsistent confirmation report already exists")
    else:save_json(dest,report)
    print("Confirmed",sum(v["status"]=="complete" for v in primary.values()),"of 14 nominal contrasts",sha(dest))


if __name__=="__main__":main()
