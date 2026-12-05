"""Evaluate frozen common-information policies on the single sealed confirmation cohort."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from confirmation_design import STRATA, verify_freeze
from heldout_observer import device_status, load_observer, save_json, sha


def read(p):return json.loads(p.read_text(encoding="utf-8"))


def heat_feedback(e,rows,var):
    from heat_control_policy import HeatScenario
    from heat_rollout import base_action,cost_components
    out=[]
    for row in rows:
        v=HeatScenario(e,row,var,True);cost=np.zeros(4);acts=[];upper=np.inf;lower=np.inf;events=0
        for t in range(200):
            v.observe(e,t,"B0-filter",10,None);est=v.estimated(t)
            u=base_action(est,v.prev,v.intercept,v.p.feedback);q=v.p.scipy_step(v.q,u)
            cost+=cost_components(q,u,v.prev,v.goal,v.p.bound);up=v.p.bound-q.max();lo=q.min()
            upper=min(upper,up);lower=min(lower,lo);events+=min(up,lo)<-1e-7
            acts.append(u.copy());v.stream.actions.append(u.copy());v.q=q;v.prev=u
        out.append(dict(parent_id=v.pid,components=cost,episode_cost=cost.sum(),actions=acts,
                        selected_index=np.full(200,-1,int),upper_distance=upper,lower_distance=lower,event_ticks=events))
    return {k:np.stack([v[k] for v in out]) for k in out[0]}


def raw_group(e,pde,source,ix,c,model,var,tune):
    k=c["kind"]
    if pde=="heat":
        from heat_control_policy import evaluate
        rows=[source[j] for j in ix]
        if k=="B0-filter":return heat_feedback(e,rows,var)
        return evaluate(e,rows,c,model,var,tune,batch=len(ix))
    if k in ("P","B4"):
        from burgers_model_policy import model_episodes
        return model_episodes(e,source,ix,model,c,len(ix))
    from burgers_continuation import episode
    predictor={"true":"RS-true","learned":"RS-learned","filter":"RS-filter"}.get(k,k)
    ending={"none":"none","tail":"continuation"}[c["ending"]]
    raw=episode(e,source,ix,model,(predictor,c["scale"],ending,c["H"]),tune,var,200,200)
    raw["episode_cost"]=raw.pop("cost")
    return raw


def model_for(e,root,system,cell,spec):
    kind=cell["kind"];device="cuda" if system=="burgers" else "cpu"
    if kind in ("P","B4"):
        key=f"{system}/{cell['family']}/{kind}/{cell['seed']}"
        return e.load_controller(kind,system,cell["seed"],root/spec["checkpoints"][key],torch.device(device))
    if kind=="learned":return load_observer(e,root/spec["settings"][system]["observer"],system,device)
    return None


def inputs(e,system,file,n):
    if system=="heat":
        from heat_control_policy import population_rows
        from run_heat import load_inputs
        values=population_rows(load_inputs(file,n),e.QMAX_HEAT);ids=np.array([v["id"] for v in values])
    else:
        with np.load(file,allow_pickle=False) as z:
            values={k:z[k] for k in ("state_true","parent_id","role","nu","disturbance_seed")}
        ids=values["parent_id"].astype(str)
    if len(set(ids))!=n or not np.array_equal(ids,np.sort(ids)):raise ValueError("Unsorted or duplicate parents")
    return values,ids


def run_cell(e,root,folder,system,src,ids,cell,spec,identity,var,tune,batch):
    suffix=f"_s{cell['seed']}" if "seed" in cell else ""
    out=folder/(cell["label"]+suffix);out.mkdir(exist_ok=True,parents=True)
    ident=dict(identity,cell=cell,batch=batch)
    fingerprint=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()
    summary=out/"receipt.json"
    if summary.exists():
        r=read(summary)
        if r["identity"]!=ident or sha(out/"endpoint.npz")!=r["endpoint_sha256"]:raise ValueError(summary)
        return
    parent=[];cost=[];components=[];hashes={};model=None;duration=0.
    for start in range(0,len(ids),batch):
        ix=np.arange(start,min(len(ids),start+batch));raw=out/f"parents_{start:03d}.npz";meta=raw.with_suffix(".json")
        if not meta.exists():
            if model is None and cell["kind"] in ("P","B4","learned"):model=model_for(e,root,system,cell,spec)
            t=time.perf_counter();values=raw_group(e,system,src,ix,cell,model,var,tune)
            if not np.array_equal(values["parent_id"].astype(str),ids[ix]) or not np.isfinite(values["episode_cost"]).all():
                raise ValueError((cell,start))
            tmp=raw.with_suffix(".partial.npz");np.savez_compressed(tmp,**values);os.replace(tmp,raw)
            save_json(meta,dict(fingerprint=fingerprint,sha256=sha(raw),seconds=time.perf_counter()-t))
        receipt=read(meta)
        if receipt["fingerprint"]!=fingerprint or sha(raw)!=receipt["sha256"]:raise ValueError(meta)
        hashes[raw.name]=receipt["sha256"];duration+=receipt["seconds"]
        with np.load(raw,allow_pickle=False) as z:
            parent.append(z["parent_id"].astype(str));cost.append(z["episode_cost"]);components.append(z["components"])
    parents=np.concatenate(parent);cost=np.concatenate(cost);components=np.concatenate(components)
    if not np.array_equal(parents,ids) or not np.allclose(components.sum(1),cost,rtol=5e-12,atol=1e-13):raise ValueError(out)
    end=out/"endpoint.npz";tmp=end.with_suffix(".partial.npz")
    np.savez_compressed(tmp,parent_id=parents,episode_cost=cost,components=components);os.replace(tmp,end)
    save_json(summary,dict(identity=ident,endpoint_sha256=sha(end),raw_groups=hashes,seconds=duration))
    print(system,cell["label"],suffix,len(ids),"complete",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("system",choices=("heat","burgers"));ap.add_argument("--stratum",choices=tuple(STRATA))
    ap.add_argument("--shards",type=int,default=1);ap.add_argument("--shard-index",type=int,default=0)
    args=ap.parse_args();archive=args.archive.resolve();root=archive.parents[1];r=args.run.resolve()
    if not 0<=args.shard_index<args.shards or (args.system=="burgers" and args.shards!=1):raise ValueError("Invalid worker allocation")
    freeze,spec=verify_freeze(root,r,"runtime");popdir=r/"data/confirmation";manifest=read(popdir/"MANIFEST.json")
    if manifest["policy_sha256"]!=sha(freeze):raise ValueError("Mismatch between input generation and current policy")
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    system=args.system;device="CPU";batch=8
    if system=="burgers":
        gpu,others=device_status()
        if others:raise RuntimeError("The H200 is occupied")
        device=gpu[2];batch=32
    se=spec["settings"][system];var=read(root/se["filter_selection"])["chosen_process_variance"]
    cells=spec["cells"][system][args.shard_index::args.shards]
    with threadpool_limits(limits=1):
        for item in manifest["rows"]:
            if item["system"]!=system or (args.stratum and args.stratum!=item["stratum"]):continue
            path=popdir/item["file"]
            if sha(path)!=item["sha256"] or item["n"]!=STRATA[item["stratum"]]:raise ValueError(path)
            src,ids=inputs(e,system,path,item["n"])
            identity=dict(policy_sha256=sha(freeze),population_sha256=sha(path),stratum=item["stratum"],system=system,device=device)
            folder=r/"results/confirmation"/system/item["stratum"]
            for cell in cells:run_cell(e,root,folder,system,src,ids,cell,spec,identity,var,se["tuning"],batch)


if __name__=="__main__":main()
