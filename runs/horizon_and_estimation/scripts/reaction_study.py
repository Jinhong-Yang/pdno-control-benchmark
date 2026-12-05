"""Freeze cell predictions before scoring a separate reaction–diffusion cohort."""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from heat_rollout import action_class,base_action,cost_components,plans
from reaction_system import ReactionPlant,advance_reaction,initial_field,scores,steady
from run_heat import Observations,sha


def save(path,obj):
    temp=path.with_suffix(".partial.json");temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8");os.replace(temp,path)


def source_hashes():
    return {name:sha(Path(__file__).with_name(name)) for name in ("reaction_study.py","reaction_system.py","heat_rollout.py","run_heat.py")}


def generated(row_id,mu,s,h):
    seed=int.from_bytes(hashlib.sha256(row_id.encode()).digest()[:8],"big")
    rng=np.random.default_rng(seed)
    k=rng.uniform(.005,.02)
    a=np.clip(s*rng.uniform(.8,1.2,2),.2,.8)
    w=rng.normal(size=8)/np.arange(1,9)
    amplitude=rng.uniform(.1,.5)
    g,rate,res=steady(k,mu,a)
    return dict(parent_id=row_id,kappa=k,mu=mu,nominal_s=s,realized_s=a.mean(),horizon=h,command=a,weights=w,
                amplitude=amplitude,goal=g,rate=rate,r=h*.02*rate,residual=res)


def prepare(target,rule_path):
    rule=json.loads(rule_path.read_text());theta=np.asarray(rule["coefficients"])
    manifest=target/"prediction_freeze.json"
    if manifest.exists():
        rec=json.loads(manifest.read_text())
        assert rec["rule_sha256"]==sha(rule_path) and rec["source_sha256"]==source_hashes()
        assert all(sha(target/entry["file"])==entry["sha256"] for entry in rec["cohorts"])
        return
    combos=[(mu,s,h) for mu in (.1,.3,.5) for s in (.3,.5,.7) for h in (4,8,16,32)]
    groups=[];ids=set();predictions=[]
    for i,params in enumerate([None]+combos):
        role="development" if params is None else "confirmation"
        count=64 if params is None else 128
        label="development" if params is None else f"cell_{i:02d}"
        data=[]
        for j in range(count):
            mu,s,h=combos[j%36] if params is None else params
            ident=f"pdno-reaction-diffusion:{role}:mu{mu}:s{s}:h{h}:parent{j:04d}"
            assert ident not in ids
            ids.add(ident)
            data.append(generated(ident,mu,s,h))
        fields={k:np.stack([d[k] for d in data]) for k in data[0]}
        path=target/(label+".npz")
        tmp=path.with_suffix(".partial.npz");np.savez_compressed(tmp,**fields);os.replace(tmp,path)
        entry={"label":label,"file":path.name,"sha256":sha(path),"n":count,"role":role,
               "unstable":int(np.sum(fields["rate"]<=0)),"max_steady_residual":float(fields["residual"].max())}
        if params is not None:
            stable=fields["rate"]>0
            r=fields["r"][stable].mean();actual_s=fields["realized_s"][stable].mean()
            fitted=float(theta@np.array([1.,np.log(r),actual_s]))
            entry.update(mu=mu,design_input=s,horizon=h,mean_r=float(r),mean_realized_input=float(actual_s),
                         predicted_pp=fitted,predicted_harm=bool(fitted>0))
            predictions.append(fitted>0)
        groups.append(entry)
    proportion=float(np.mean(predictions))
    save(manifest,{"rule_sha256":sha(rule_path),"rule":rule,"source_sha256":source_hashes(),"cohorts":groups,
                   "fraction_cells_predicted_harm":proportion,"both_classes_at_least_quarter":.25<=proportion<=.75,
                   "created_before_closed_loop_outcomes":True,
                   "protocol":"Separated parent namespaces; no outcomes used to assign class. Fixed reachable goal, causal observed B0 command, original heat input/slew limits and state bounds. Four Strang substeps at 256 interior nodes."})
    print("prediction freeze",sha(manifest),"class fraction",proportion,flush=True)


def trajectory(engine,row,mode):
    h=int(row["horizon"]);p=ReactionPlant(row["kappa"],row["mu"],row["command"],row["goal"])
    q=initial_field(row["weights"],row["amplitude"],256)
    prev=np.ones(2)*(.0 if mode=="zero" else .4)
    schedule=Observations(engine,str(row["parent_id"]),np.array([row["kappa"],row["mu"],0,1,.1,.02,.16,128],np.float32),200,False)
    args=(p.r,p.inverse,p.force,p.substeps,p.exp_half,p.logistic)
    carry=prev.copy();steps=-1;vals=np.full(200,np.nan);components=np.zeros((200,4));atype=np.empty(200,np.int8);box=np.zeros(200,bool)
    for t in range(200):
        nominal,_=schedule.at(q,t,p.goal,prev,p,p.intercept,False)
        if mode=="base":
            u=nominal;kind="command"
        elif mode=="base_true":
            u=base_action(q,prev,p.intercept,p.feedback);kind="feedback"
        elif mode=="zero":
            u=np.zeros(2);kind="hold"
        else:
            ht=min(h,200-t)
            cmds,holds,kinds=plans(prev,nominal,ht,mode=="tail_feedback",False,carry,steps)
            v,first=scores(q,prev,cmds,holds,ht,200-t,mode.startswith("tail"),.05*(ht-1) if mode=="original" else 0.,
                           p.goal,p.intercept,p.feedback,p.bound,*args)
            i=int(np.argmin(v));u=first[i];vals[t]=v[i];carry=cmds[i].copy();steps=max(holds[i]-1,0);kind=kinds[i]
        atype[t]=action_class(u,nominal,prev,kind)
        box[t]=bool(np.any((u<1e-12)|(u>1-1e-12)))
        nxt=advance_reaction(q,u,*args)
        components[t]=cost_components(nxt,u,prev,p.goal,p.bound)
        schedule.actions.append(u.copy());q,prev=nxt,u
    total=components.sum()
    resid=np.nan if np.isnan(vals[0]) else float(np.max(np.r_[vals[1:],0.]-vals+components.sum(axis=1)-1e-9*np.abs(vals)))
    return total,resid,components.sum(axis=0),np.bincount(atype,minlength=5)/200.,box.mean()


def refinement(row):
    from scipy.linalg import solve_banded
    output={}
    for n,sub in ((128,8),(256,4),(256,8),(256,16),(512,8)):
        goal,_,_=steady(row["kappa"],row["mu"],row["command"],n)
        p=ReactionPlant(row["kappa"],row["mu"],row["command"],goal,sub)
        q=initial_field(row["weights"],row["amplitude"],n)
        previous=np.full(2,.4)
        for t in range(200):
            u=np.clip(np.array([.4+.17*np.sin(.07*t),.4+.15*np.cos(.05*t)]),previous-.1,previous+.1)
            q=advance_reaction(q,u,p.r,p.inverse,p.force,sub,p.exp_half,p.logistic);previous=u
        output[n,sub]=q
    res={}
    ref=output[256,16]
    for s in (4,8):
        res["temporal_"+str(s)]=np.linalg.norm(output[256,s]-ref)/np.linalg.norm(ref)
    reference=np.r_[0.,output[512,8],0.]
    for n in (128,256):
        q=output[n,8]
        g=np.interp(np.arange(1,n+1)/(n+1),np.linspace(0,1,514),reference)
        res["spatial_"+str(n)]=np.linalg.norm(q-g)/np.linalg.norm(g)
    return res


def run_group(job):
    archive,inputs,results,entry,fingerprint=job
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as engine
    label=entry["label"];out=results/(label+".npz");rp=out.with_suffix(".json")
    if rp.exists():
        old=json.loads(rp.read_text());assert old["freeze_sha256"]==fingerprint and old["result_sha256"]==sha(out)
        return label,"verified"
    source=inputs/entry["file"]
    assert sha(source)==entry["sha256"]
    start=time.perf_counter()
    with np.load(source,allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    arms=["base","zero","original","normalized","tail"]
    if entry["role"]=="development":
        arms.extend(["base_true","tail_feedback"])
    saved={"parent_id":a["parent_id"],"stable":a["rate"]>0}
    with threadpool_limits(limits=1):
        byarm={ar:[] for ar in arms};refine=[]
        for i in range(entry["n"]):
            row={k:v[i] for k,v in a.items()}
            for ar in arms:
                byarm[ar].append(trajectory(engine,row,ar))
            if entry["role"]=="development":
                refine.append(refinement(row))
        for ar,items in byarm.items():
            for j,key in enumerate(("cost","bellman","components","choice_frequency","saturation")):
                saved[ar+"_"+key]=np.stack([r[j] for r in items])
        if refine:
            for k in refine[0]:
                saved[k]=np.array([r[k] for r in refine])
            if (np.max(saved["tail_feedback_bellman"])>0 or
                np.any(saved["tail_feedback_cost"]>saved["base_true_cost"]*(1+1e-6))):
                raise ArithmeticError("Full-grid feedback/remainder check failed")
    tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**saved);os.replace(tmp,out)
    save(rp,{"input_sha256":entry["sha256"],"freeze_sha256":fingerprint,"result_sha256":sha(out),
             "seconds":time.perf_counter()-start,"n":entry["n"],"arms":arms,"device":"CPU"})
    return label,round(time.perf_counter()-start,1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["prepare","development","confirmation"])
    ap.add_argument("archive",type=Path);ap.add_argument("rule",type=Path);ap.add_argument("folder",type=Path)
    ap.add_argument("--workers",type=int,default=4)
    a=ap.parse_args()
    target=a.folder.resolve();inputs=target/"inputs";results=target/"results"
    inputs.mkdir(parents=True,exist_ok=True);results.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        if a.mode=="prepare":
            prepare(inputs,a.rule)
            return
        path=inputs/"prediction_freeze.json";record=json.loads(path.read_text());fingerprint=sha(path)
        assert record["rule_sha256"]==sha(a.rule) and record["source_sha256"]==source_hashes()
        if a.mode=="confirmation":
            dev=json.loads((results/"development.json").read_text())
            assert dev["freeze_sha256"]==fingerprint and dev["result_sha256"]==sha(results/"development.npz")
        groups=[(a.archive.resolve(),inputs,results,g,fingerprint) for g in record["cohorts"] if g["role"]==a.mode]
        if a.mode=="development":
            print(run_group(groups[0]),flush=True)
        else:
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                for r in pool.map(run_group,groups):
                    print(*r,flush=True)


if __name__=="__main__":
    main()
