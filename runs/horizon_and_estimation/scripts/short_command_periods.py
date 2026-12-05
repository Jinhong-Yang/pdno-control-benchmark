"""Replay measured request latency at shorter assumed periods while keeping plant time fixed."""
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
from scipy.fft import dst,idst
from threadpoolctl import threadpool_limits

from heldout_observer import device_status,save_json,sha


def trace_for(archive,label):
    paths=[archive/"results/request_latency"/f"session{s}"/(label+".npz") for s in (1,2,3)]
    vals=[];h={}
    for f in paths:
        m=json.loads((f.parent/"RESULT.json").read_text())
        row=next(v for v in m["rows"] if v["cell"]["id"]==label)
        assert sha(f)==row["raw_sha256"]
        with np.load(f,allow_pickle=False) as z:
            vals.append(z["latency_ns"])
        h[f.parent.name]=row["raw_sha256"]
    trace=np.concatenate(vals)
    assert len(trace)==15000 and np.all(trace>0)
    return trace,h


class HeatSubsteps:
    def __init__(self,p):
        n=len(p.x);dt=.02/80
        rates=4*p.kappa*(n+1)**2*np.sin(.5*np.pi*p.x)**2+p.decay
        outer=(1-.5*dt*rates)/(1+.5*dt*rates)
        self.pow=outer**np.arange(81)[:,None]
        b=dt*dst(p.basis,type=1,norm="ortho",axis=1)/(1+.5*dt*rates)
        self.response=np.vstack([np.zeros((1,n)),np.cumsum(self.pow[:-1],axis=0)])[:,None,:]*b[None]
        # Compare grouped powers with direct CN microsteps on a deterministic fixture.
        initial=np.sin(np.pi*p.x);old=np.array([.2,.3]);new=np.array([.4,.1])
        for d in (0,13,80):
            q=dst(initial,type=1,norm="ortho")
            for j in range(80):
                q=outer*q+(old if j<d else new)@b
            ref=idst(q,type=1,norm="ortho")
            if np.max(abs(ref-self.advance(initial,old,new,d)))>1.e-11:
                raise ValueError("Composed CN microsteps differ from direct stepping")

    def advance(self,q,old,new,d):
        after=80-d
        z=self.pow[80]*dst(q,type=1,norm="ortho")
        z+=self.pow[after]*(old@self.response[d])+new@self.response[after]
        return idst(z,type=1,norm="ortho")


@torch.inference_mode()
def heat(e,data,cell,model,trace,period):
    from pdno.controllers.linear import _heat_gain
    from heat_rollout import HeatPlant,cost_components
    from heat_short_forecasts import reference
    from run_heat import Observations
    compiled=[]
    for lo in range(0,len(data["parent_id"]),8):
        ix=list(range(lo,min(lo+8,len(data["parent_id"]))));n=len(ix)
        q=[data["initial"][i].astype(float) for i in ix];prev=np.full((n,2),.4)
        ps=[HeatPlant(float(data["kappa"][i]),float(data["decay"][i]),e.QMAX_HEAT,_heat_gain) for i in ix]
        sol=[HeatSubsteps(p) for p in ps];ids=data["parent_id"][ix].astype(str)
        offsets=np.array([int.from_bytes(hashlib.sha256(p.encode()).digest()[:8],"big")%len(trace) for p in ids])
        streams=[Observations(e,pid,np.array([p.kappa,p.decay,0,1,.1,.02,.16,128],np.float32),200,False) for p,pid in zip(ps,ids)]
        goals=[(data["goal"][i].astype(float),data["goal_step_field"][i].astype(float)) for i in ix]
        terms=[[p.goal_terms(v)[0] for v in g] for p,g in zip(ps,goals)]
        cost=np.zeros((n,4));act=np.empty((n,200,2));miss=np.zeros((n,200),bool);delays=np.zeros((n,200),np.int8)
        x,tau=e._grid("heat",torch.device("cpu"));kind=cell["predictor"]
        for t in range(200):
            gix=[int(data["goal_step_tick"][i]>=0 and t>=data["goal_step_tick"][i]) for i in ix]
            eo=[o.at(q[j],t,goals[j][gix[j]],prev[j],p,terms[j][gix[j]],kind in ("P","B4"),modes=cell.get("B0_modes",7),input_weight=cell.get("B0_R",.1)) for j,(p,o) in enumerate(zip(ps,streams))]
            desired=np.stack([v[0] for v in eo])
            if kind in ("P","B4","RS-true"):
                # Use the measured request's complete, fixed eight-step decision and 128-point score.
                cmd=np.stack([e.candidates("heat",pr.astype(np.float32),n_.astype(np.float32),cell["K"]) for pr,n_ in zip(prev,desired)])
                if kind=="RS-true":
                    futures=[]
                    for j,p in enumerate(ps):
                        ref=reference(q[j],cmd[j].astype(float),8,p.r,p.c,p.inverse,p.forcing)
                        rg=ref.reshape(-1,256)
                        futures.append(np.stack([e.restrict_field(f,"heat") for f in rg]).reshape(len(cmd[j]),8,128))
                    field=np.stack(futures)
                else:
                    o={k:torch.as_tensor(np.stack([v[1][k] for v in eo])) for k in e.OBS_KEYS}
                    field=model(o,torch.as_tensor(cmd),x,tau).numpy()
                target=np.stack([e.restrict_field(goals[j][gix[j]],"heat") for j in range(n)])
                vals=e.batch_score(field,target,cmd,prev,e.QMAX_HEAT,"heat",cell["score"])
                desired=cmd[np.arange(n),vals.argmin(1)]
            ns=trace[(offsets+t)%len(trace)]
            delay=np.zeros(n,int) if period==0 else np.minimum(80,np.ceil(ns/(period*1e6/80)).astype(int))
            for j,p in enumerate(ps):
                u=np.clip(desired[j],np.maximum(0.,prev[j]-.1),np.minimum(1.,prev[j]+.1))
                q[j]=sol[j].advance(q[j],prev[j],u,int(delay[j]))
                applied=prev[j] if delay[j]==80 else u
                components=cost_components(q[j],applied,prev[j],goals[j][gix[j]],p.bound)
                frac=delay[j]/80
                components[1]=.01*(frac*(prev[j]@prev[j])+(1-frac)*(u@u))
                cost[j]+=components;act[j,t]=applied;streams[j].actions.append(applied.copy());prev[j]=applied
            miss[:,t]=delay>=80;delays[:,t]=delay
        compiled.append(dict(parent_id=ids,episode_cost=cost.sum(1),action=act,deadline_miss=miss,delay_inner_steps=delays))
    return {k:np.concatenate([q[k] for q in compiled]) for k in compiled[0]}


def worker(task):
    archive,run,pde,cell,n=task;root=archive.parents[1];sys.path.insert(0,str(archive/"scripts"))
    import evaluation_v2 as e
    from run_heat import load_inputs
    folder=run/"results/command_periods"/pde;folder.mkdir(exist_ok=True,parents=True)
    src=e.legacy.source_for(pde);trace,checks=trace_for(archive,cell["id"])
    c=cell.copy();c["feedback_rollout"]=False
    cp=root/c["checkpoint"] if c.get("checkpoint") else None
    if cp:assert c["checkpoint_sha256"]==sha(cp)
    if pde=="heat":
        data=load_inputs(src,n)
        model=e.load_controller(c["predictor"],pde,c["seed"],cp,torch.device("cpu")) if cp else None
    else:
        import evaluation_latency as el
        dev,active=device_status()
        # One worker may own a context left over from its preceding policy.
        if any(str(pid)!=str(os.getpid()) for pid in active):
            raise RuntimeError("A different compute process occupies the H200")
        if c["family_label"]=="B0_tuned":c["predictor"]="B0-tuned"
        el.MODEL=el.load_controller(c["predictor"],pde,c["seed"],cp,torch.device("cuda")) if cp else None
        with np.load(src,allow_pickle=False) as z:
            data={k:z[k] for k in ("parent_id","nu","role","disturbance_seed")};data["state_true"]=z["state_true"][:,:1]
        ix=np.argsort(data["parent_id"].astype(str),kind="stable")[:n]
    for period in (0,5,10):
        name=cell["id"]+f"_period{period}";out=folder/(name+".npz");meta=out.with_suffix(".json")
        ident=dict(driver_sha256=sha(Path(__file__)),source_sha256=sha(src),checkpoint_sha256=sha(cp) if cp else None,
             trace_sha256=checks,period_ms=period,n=n,cell=c,plant_outer_dt=.02,microsteps=80)
        if meta.exists():
            rec=json.loads(meta.read_text());assert rec["identity"]==ident and rec["result_sha256"]==sha(out)
            continue
        started=time.perf_counter()
        with threadpool_limits(limits=1):
            if pde=="heat":
                vals=heat(e,data,c,model,trace,period)
            else:
                el.TRACE=trace*int(20/period) if period else np.zeros_like(trace)
                cfg={**c,"fractional_delay":True}
                chunks=[el.evaluate_chunk(data,ix[j:j+64],pde,cfg) for j in range(0,n,64)]
                vals={k:np.concatenate([v[source] for v in chunks]) for k,source in
                      (("parent_id","parent_id"),("episode_cost","episode_control_cost"),("action","action_applied"),
                       ("deadline_miss","deadline_miss"),("delay_inner_steps","delay_inner_steps"))}
        if not np.all(np.isfinite(vals["episode_cost"])) or np.any(vals["deadline_miss"]!=(vals["delay_inner_steps"]==80)):
            raise ValueError("Invalid simulated timing endpoint")
        tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**vals);os.replace(tmp,out)
        save_json(meta,dict(identity=ident,result_sha256=sha(out),seconds=time.perf_counter()-started,
                            deadline_miss_fraction=float(vals["deadline_miss"].mean()),mean_cost=float(vals["episode_cost"].mean())))
    return cell["id"]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("system",choices=["heat","burgers"]);ap.add_argument("--workers",type=int,default=2);a=ap.parse_args()
    arch=a.archive.resolve();sys.path.insert(0,str(arch/"scripts"));from latency_session import roster
    cells=[v for v in roster(json.loads((arch/"evidence/heldout_policy.json").read_text())) if v["pde"]==a.system]
    args=[(arch,a.run.resolve(),a.system,c,128) for c in cells]
    if a.system=="heat":
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for label in ex.map(worker,args):print(label,flush=True)
    else:
        for job in args:print(worker(job),flush=True)


if __name__=="__main__":
    main()
