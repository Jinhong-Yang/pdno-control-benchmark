"""Compare continuous, move-blocked and candidate controls under identical NH terminal information."""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from finite_heat_mpc import CondensedPlan,FiniteTerminal
from heat_rollout import HeatPlant,advance,cost_components,plans
from heldout_observer import load_observer,save_json,sha
from modal_estimator import FixedLagFilter,ModalDynamics
from run_heat import Observations,load_inputs


@torch.inference_mode()
def episode(e,d,i,plant,term,cache,observer,variance,pred,move,H,steps):
    start=time.perf_counter();q=d["initial"][i].astype(float);nxt=np.empty_like(q)
    pid=str(d["parent_id"][i]);stress=str(d["role"][i])=="locked_delay_dropout"
    k=plant.kappa;rho=plant.decay;prev=np.full(2,.4)
    stream=Observations(e,pid,np.array([k,rho,0,1,.1,.02,.16,128],np.float32),200,stress)
    filt=FixedLagFilter(ModalDynamics("heat",(k,rho),16),variance) if pred=="filter" else None
    coords=torch.arange(1,257,dtype=torch.float32)/257
    components=np.zeros((steps,4));actions=np.zeros((steps,2));kkts=np.zeros(steps);iterations=np.zeros(steps,int)
    for t in range(steps):
        goal=term.goals[t];intercept=term.intercepts[t]
        nominal,obs=stream.at(q,t,goal,prev,plant,intercept,pred=="learned")
        if pred=="learned":
            tensors={name:torch.as_tensor(obs[name]).unsqueeze(0) for name in e.OBS_KEYS}
            estimate=observer.predict_initial(tensors,coords)[0].numpy().astype(float)
        elif pred=="filter":
            stamp=stream.schedule["sensor_capture"][t];mask=stamp>=0;ix=np.flatnonzero(mask);y=np.zeros(16)
            y[ix]=stream.sensor[stamp[ix],ix];estimate=filt.update(t,y,stamp,mask,prev)
        else:
            estimate=q
        h=min(H,term.ticks-t);blocks={"grid":1,"two":2,"four":4,"free":h}[move]
        key=(h,min(h,blocks))
        if key not in cache:
            cache[key]=CondensedPlan(term,*key)
        planner=cache[key]
        if move=="grid":
            commands=plans(prev,nominal,h,False,False,prev,-1)[0]
            u,_=planner.grid(t,estimate,prev,commands)
        else:
            u,kkts[t],iterations[t]=planner.solve(t,estimate,prev)
        if np.max(np.maximum(-u,u-1))>1.e-7 or np.max(abs(u-prev))>.1000001:
            raise ValueError(("Infeasible planned command",t,u,prev))
        # The simulator applies its own projection, including solver roundoff at actuator limits.
        u=np.clip(u,np.maximum(0,prev-.1),np.minimum(1,prev+.1))
        advance(q,nxt,u,plant.r,plant.c,plant.inverse,plant.forcing)
        components[t]=cost_components(nxt,u,prev,goal,plant.bound)
        actions[t]=u;stream.actions.append(u.copy());prev=u;q,nxt=nxt,q
    return dict(episode_cost=components.sum(),components=components.sum(0),actions=actions,kkt=kkts,solver_iterations=iterations,
                seconds=time.perf_counter()-start)


def perform(job):
    arch,pop,run,tar,i,fp,smoke,n,stages=job
    sys.path.insert(0,str(arch/"scripts"));import evaluation_v2 as e
    from pdno.controllers.linear import _heat_gain
    d=load_inputs(pop,n);out=tar/f"parent_{i:03d}.npz";meta=out.with_suffix(".json")
    if meta.exists():
        rec=json.loads(meta.read_text());assert rec["fingerprint"]==fp and rec["sha256"]==sha(out)
        return i,rec["max_kkt"],"verified"
    with threadpool_limits(limits=1):
        k=float(d["kappa"][i]);rho=float(d["decay"][i]);plant=HeatPlant(k,rho,e.QMAX_HEAT,_heat_gain)
        goals=np.tile(d["goal"][i].astype(float),(200,1));sw=int(d["goal_step_tick"][i])
        if sw>=0:
            goals[sw:]=d["goal_step_field"][i]
        term=FiniteTerminal(plant,goals);cache={};err=term.validation(d["initial"][i])
        population=arch.parents[1]
        jobs=json.loads((arch/"config/control_protocol.json").read_text())["jobs"]
        ck=population/next(j["checkpoint"] for j in jobs if j["id"]=="RSobs_NH_K10_aligned")
        observer=load_observer(e,ck,"heat","cpu");v=json.loads((run/"results/estimators/heat_frozen.json").read_text())["chosen_process_variance"]
        recs={"parent_id":d["parent_id"][i],"terminal_error":err};mx=0.
        for H in ((8,16,32) if not smoke else (8,)):
            for move in ("grid","two","four","free"):
                for pred in ("true","learned","filter"):
                    group=f"{pred}_{move}_h{H}";row=episode(e,d,i,plant,term,cache,observer,v,pred,move,H,stages)
                    recs.update({group+"_"+k:v for k,v in row.items()});mx=max(mx,float(row["kkt"].max()))
        assert mx<=1.e-6
        temp=out.with_suffix(".partial.npz");np.savez_compressed(temp,**recs);os.replace(temp,out)
        save_json(meta,{"fingerprint":fp,"max_kkt":mx,"sha256":sha(out),"terminal_validation_error":err})
        return i,mx,"computed"


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("population",type=Path);ap.add_argument("--workers",type=int,default=3);ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--cohort",default="development");ap.add_argument("--n",type=int,default=128);a=ap.parse_args()
    arch=a.archive.resolve();run=a.run.resolve();pop=a.population.resolve()
    tar=run/"results"/("finite_mpc_smoke" if a.smoke else "finite_mpc_"+a.cohort);tar.mkdir(parents=True,exist_ok=True)
    src=[Path(__file__),Path(__file__).with_name("finite_heat_mpc.py"),Path(__file__).with_name("heat_rollout.py"),Path(__file__).with_name("run_heat.py"),
         Path(__file__).with_name("modal_estimator.py"),run/"results/estimators/heat_frozen.json",pop]
    ck=next(j["checkpoint"] for j in json.loads((arch/"config/control_protocol.json").read_text())["jobs"] if j["id"]=="RSobs_NH_K10_aligned")
    src.append(arch.parents[1]/ck)
    n=a.n;steps=4 if a.smoke else 200
    cfg=dict(sources={p.name:sha(p) for p in src},smoke=a.smoke,cohort=a.cohort,parents=n,steps=steps,
             goal_availability="Both continuous and candidate controllers receive the same full goal schedule for their terminal value and within-horizon tracking.",
             terminal="Full 256-point CN dynamics, exact finite unprojected B0 feedback to step 200. Bounds penalized inside the online horizon only.",
             groups=["grid","two","four","free"],predictors=["true","learned","filter"],horizons=[8] if a.smoke else [8,16,32],
             solver="OSQP absolute and relative tolerance 1e-9, polishing; solve piecewise-quadratic hinge cost to verified full-gradient KKT.")
    fp=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    if (tar/"design.json").exists():
        assert json.loads((tar/"design.json").read_text())["fingerprint"]==fp
    else:
        save_json(tar/"design.json",dict(cfg,fingerprint=fp))
    order=[0,1] if a.smoke else list(range(n))
    jobs=[(arch,pop,run,tar,i,fp,a.smoke,n,steps) for i in order]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,m,how in ex.map(perform,jobs):
            print("finite heat MPC",i,how,"max KKT",m,flush=True)
    rows=[];parents=[];maxerr=0.;maxk=0.
    for i in order:
        f=tar/f"parent_{i:03d}.npz";meta=json.loads(f.with_suffix(".json").read_text())
        assert meta["fingerprint"]==fp and meta["sha256"]==sha(f)
        maxerr=max(maxerr,meta["terminal_validation_error"]);maxk=max(maxk,meta["max_kkt"])
        with np.load(f,allow_pickle=False) as z:
            parents.append(str(z["parent_id"]));rows.append({k:float(z[k]) for k in z if k.endswith("_episode_cost")})
    assert len(parents)==len(set(parents))==len(order)
    result=dict(parents=parents,maximum_terminal_replay_relative_error=maxerr,maximum_relative_KKT=maxk,smoke=a.smoke,fingerprint=fp)
    if not a.smoke:
        result["costs"]={k:float(np.mean([v[k] for v in rows])) for k in rows[0]}
        if a.cohort=="development":
            with np.load(arch/"results/factorial_records/heat/B0_archived.npz",allow_pickle=False) as b:
                ix=np.argsort(b["parent_id"].astype(str));assert b["parent_id"][ix].astype(str).tolist()==parents
                denom=b["episode_control_cost"][ix]
            draw=np.random.default_rng(2026120359).integers(0,n,(10000,n));contrasts={}
            for H in (8,16,32):
                for pred in ("true","learned","filter"):
                    for move in ("two","four","free"):
                        delta=100*np.array([v[f"{pred}_{move}_h{H}_episode_cost"]-v[f"{pred}_grid_h{H}_episode_cost"] for v in rows])
                        vals=delta[draw].mean(1)
                        contrasts[f"{pred}_{move}_h{H}"]={"pp":delta.mean()/denom.mean(),"ci95":np.quantile(vals/denom.mean(),[.025,.975]).tolist(),
                             "ci95_joint_B0":np.quantile(vals/denom[draw].mean(1),[.025,.975]).tolist()}
            result["continuous_minus_same_terminal_grid"]=contrasts
    save_json(tar/"summary.json",result)


if __name__=="__main__":
    main()
