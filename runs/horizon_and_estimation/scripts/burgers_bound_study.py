"""Burgers bound screening with independent, multistart shooting and causal online comparators."""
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

from burgers_continuation import Stream,as_gpu,step
from burgers_model_policy import prolong
from heldout_observer import device_status,load_observer,save_json,sha
from low_viscosity_resolution import layout


RATIOS=(.70,.85,.97)


def make_population(n,cohort,identifier=""):
    from pdno.data.generate import _burgers_initial,_rng_for
    ids=np.array([f"pdno-bound-control:burgers:{cohort}:{identifier}:{i:04d}" for i in range(n)])
    initial=[];nu=[];seeds=[]
    for pid in ids:
        g=_rng_for(str(pid));nu.append(g.uniform(.01,.03));initial.append(_burgers_initial(g,256))
        seeds.append(int.from_bytes(hashlib.sha256(pid.encode()).digest()[:7],"big")+2)
    return ids,np.stack(initial),np.array(nu),seeds


def pulses(e,seeds):
    return as_gpu(np.stack([p if (p:=e.truth_pulse(s)) is not None else np.zeros(256) for s in seeds]))[:,None,:]


def components(q,u,prev,bound):
    return torch.stack([q.square().mean(-1),.01*u.square().sum(-1),.05*(u-prev).square().sum(-1),
              10*(q.abs()-bound[:,None,None]).clamp_min(0).square().mean(-1)],-1)


def uncontrolled(e,q0,nu,extra):
    bank=e.BurgersHorizonCUDA(nu,1);bank.q.copy_(as_gpu(q0)[:,None]);zero=as_gpu(np.zeros((len(q0),1,2)))
    peak=torch.zeros(len(q0),device="cuda",dtype=torch.float64)
    for t in range(200):
        q=step(bank,zero,extra if t==100 else None);peak=torch.maximum(peak,q.abs().amax((1,2)))
    return peak.cpu().numpy()


@torch.inference_mode()
def online(e,ids,initial,nu,extra,limit,kind,weight,model):
    n=len(ids);B=torch.arange(n,device="cuda");bounds=as_gpu(limit)
    materials=layout(nu);materials[:,6]=limit
    stream=Stream(e,ids,["locked_delay_dropout"]*n,materials)
    x,tau=e._grid("burgers",torch.device("cuda"));grid=torch.arange(256,device="cuda",dtype=torch.float32)/256
    plant=e.BurgersHorizonCUDA(nu,1);bank=e.BurgersHorizonCUDA(nu,10) if kind in ("true","learned") else None
    q=as_gpu(initial);previous=np.zeros((n,2));hist=np.zeros((n,200,2));cs=np.zeros((n,4));distance=np.full(n,np.inf);duration=np.zeros(n,int)
    for t in range(200):
        h=min(8,200-t);obs,nominal=stream.observe(q.cpu().numpy(),t,previous)
        last=as_gpu(previous)
        if kind=="B0":
            u=as_gpu(nominal)
        else:
            cmd=torch.as_tensor(np.stack([e.candidates("burgers",p.astype(np.float32),a.astype(np.float32),10) for p,a in zip(previous,nominal)]),device="cuda")
            if kind in ("P","B4"):
                path=prolong(model(e.observation_batch(obs),cmd,x,tau)[:,:,:h]).to(torch.float64)
            else:
                prior=q if kind=="true" else model.predict_initial(e.observation_batch(obs),grid).to(torch.float64)
                bank.q.copy_(prior[:,None,:]);commands=cmd.double()
                path=torch.stack([step(bank,commands).clone() for _ in range(h)],2)
            score=path.square().mean((-1,-2))+weight*(path.abs()-bounds[:,None,None,None]).clamp_min(0).square().mean((-1,-2))
            score+=.01*cmd.double().square().sum(-1)+.05/h*(cmd-last[:,None]).square().sum(-1)
            u=cmd[B,score.argmin(1)].double()
        plant.q.copy_(q[:,None]);q=step(plant,u[:,None],extra if t==100 else None)[:,0].clone()
        margin=(bounds-q.abs().amax(1)).cpu().numpy();duration+=margin< -1.e-7;distance=np.minimum(distance,margin)
        cs+=components(q[:,None],u[:,None],last[:,None],bounds)[:,0].cpu().numpy()
        previous=u.cpu().numpy();hist[:,t]=previous
        for j in range(n):
            stream.actions[j].append(previous[j].copy())
    return dict(actions=hist,components=cs,episode_cost=cs.sum(1),upper_distance=distance,event_ticks=duration)


def shoot(e,ids,initial,nu,extra,limit):
    n=len(ids);K=24;knots=6;rounds=5
    generators=[np.random.default_rng(int.from_bytes(hashlib.sha256((pid+"-offline-shooting").encode()).digest()[:8],"big")) for pid in ids]
    solver=e.BurgersHorizonCUDA(nu,K);bounds=as_gpu(limit)
    mean=np.zeros((n,knots,2));sigma=np.full_like(mean,.65);best_v=np.full(n,np.inf);best_J=np.full(n,np.inf)
    best_seq=np.zeros((n,200,2));best_knots=np.zeros_like(mean)
    for round_ in range(rounds):
        draws=np.stack([g.normal(m,s,size=(K,knots,2)).clip(-1,1) for g,m,s in zip(generators,mean,sigma)])
        draws[:,0]=0.;draws[:,1]=best_knots;controls=as_gpu(draws)
        solver.q.copy_(as_gpu(initial)[:,None,:]);u=as_gpu(np.zeros((n,K,2)))
        distances=torch.full((n,K),float("inf"),dtype=torch.float64,device="cuda");cost=torch.zeros_like(distances);sequences=[]
        for t in range(200):
            at=t*(knots-1)/199;j=min(int(at),knots-2);frac=at-j
            target=(1-frac)*controls[:,:,j]+frac*controls[:,:,j+1]
            last=u;u=torch.minimum(torch.maximum(target,last-.15),last+.15)
            q=step(solver,u,extra if t==100 else None);distances=torch.minimum(distances,bounds[:,None]-q.abs().amax(-1))
            cost+=components(q,u,last,bounds).sum(-1);sequences.append(u.clone())
        vals=cost.cpu().numpy();violation=np.maximum(0.,-distances.cpu().numpy())
        seq=torch.stack(sequences,2).cpu().numpy()
        for b in range(n):
            # Any zero-event witness outranks a violating trajectory. Feasible starts are ranked by the actual total cost.
            rank=np.lexsort((vals[b],np.where(violation[b]<=1.e-7,0.,violation[b])))
            j=int(rank[0]);v=violation[b,j];J=vals[b,j]
            if (0 if v<=1.e-7 else v,J)<(0 if best_v[b]<=1.e-7 else best_v[b],best_J[b]):
                best_v[b]=v;best_J[b]=J;best_seq[b]=seq[b,j];best_knots[b]=draws[b,j]
            elite=draws[b,rank[:6]];mean[b]=elite.mean(0);sigma[b]=np.maximum(.035,elite.std(0))
    return dict(actions=best_seq,maximum_exceedance=best_v,episode_cost=best_J,zero_event_witness=best_v<=1.e-7)


def group(e,archive,folder,n,ratio,cohort,source,checkpoint,full):
    discriminator="" if cohort=="development" else str(ratio)
    ids,initial,nu,seeds=make_population(n,cohort,discriminator)
    extra=pulses(e,seeds);prefix=f"{cohort}_{round(ratio*100):02d}";parts={}
    arm_list=[("true",0,None),("offline",10,None)]
    if full:
        arm_list+=[("B0",10,None),("true",10,None),("learned",0,None),("learned",10,None)]
        arm_list +=[(m,10,s) for m in ("P","B4") for s in (11,23,37)]
    peak=uncontrolled(e,initial,nu,extra);limit=ratio*peak
    for kind,weight,seed in arm_list:
        name=f"{kind}_w{weight}_s{seed}";f=folder/(prefix+"_"+name+".npz");meta=f.with_suffix(".json")
        cp=checkpoint.get((kind,seed));model=None
        identity=dict(ratio=ratio,cohort=cohort,kind=kind,weight=weight,seed=seed,n=n,sources=source,checkpoint_sha256=sha(cp) if cp else None)
        if meta.exists():
            rec=json.loads(meta.read_text());assert rec["identity"]==identity and rec["result_sha256"]==sha(f)
        else:
            start=time.perf_counter()
            if cp:
                model=load_observer(e,cp,"burgers","cuda") if kind=="learned" else e.load_controller(kind,"burgers",seed,cp,torch.device("cuda"))
            chunks=[]
            for j in range(0,n,16):
                sl=slice(j,j+16)
                chunks.append(shoot(e,ids[sl],initial[sl],nu[sl],extra[sl],limit[sl]) if kind=="offline" else
                       online(e,ids[sl],initial[sl],nu[sl],extra[sl],limit[sl],kind,weight,model))
            result={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
            tmp=f.with_suffix(".partial.npz");np.savez_compressed(tmp,parent_id=ids,bound=limit,uncontrolled_peak=peak,nu=nu,**result);os.replace(tmp,f)
            save_json(meta,dict(identity=identity,result_sha256=sha(f),seconds=time.perf_counter()-start))
        with np.load(f,allow_pickle=False) as z:
            assert np.array_equal(z["parent_id"],ids)
            parts[name]={k:z[k] for k in z.files if k in ("episode_cost","upper_distance","event_ticks","maximum_exceedance","zero_event_witness")}
    events=parts["true_w0_sNone"]["event_ticks"]>0;offline=parts["offline_w10_sNone"];saved=int((events&offline["zero_event_witness"]).sum())
    summary=dict(cohort=cohort,n=n,ratio=ratio,penalty_off_events=int(events.sum()),events_with_zero_event_witness=saved,
          search_witness_count=int(offline["zero_event_witness"].sum()),active=bool(events.mean()>=.10 and saved>=.5*events.sum()))
    if full:
        arms={}
        for name,row in parts.items():
            if name.startswith("offline"):
                continue
            arms[name]=dict(event_fraction=float(np.mean(row["event_ticks"]>0)),mean_exceedance=float(np.maximum(-row["upper_distance"],0).mean()),
               minimum_clearance_quantiles=np.quantile(row["upper_distance"],[0,.25,.5,.75,1]).tolist(),
               mean_cost=float(row["episode_cost"].mean()),mean_cost_minus_best_offline_found=float((row["episode_cost"]-offline["episode_cost"]).mean()))
        summary["arms"]=arms
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("output",type=Path);a=ap.parse_args()
    arch=a.archive.resolve();root=arch.parents[1];sys.path.insert(0,str(arch/"scripts"));import evaluation_v2 as e
    dev,active=device_status()
    if active:raise RuntimeError("Requested H200 already has a compute process")
    a.output.mkdir(parents=True,exist_ok=True)
    sources={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("burgers_model_policy.py"),Path(__file__).with_name("burgers_continuation.py"),Path(e.__file__))}
    design=dict(ratios=list(RATIOS),n_development=32,n_new_if_active=128,target=0,threshold="fraction of maximum absolute zero-input advanced state, including the same disturbance",
                constraint="symmetric physical velocity bound",inputs="delay/dropout observation schedule, bound known to all models",
                offline="24 independent starts, 6 control knots, 5 search rounds, including a zero trajectory and best previous trajectory; best offline solution found",
                sources=sources)
    d=a.output/"design.json"
    if d.exists():assert json.loads(d.read_text())==design
    else:save_json(d,design)
    jobs=json.loads((arch/"config/control_protocol.json").read_text())["jobs"]
    ck={(m,s):root/next(j["checkpoint"] for j in jobs if j["pde"]=="burgers" and j["predictor"]==m and j.get("seed")==s) for m in ("P","B4") for s in (11,23,37)}
    ck["learned",None]=root/next(j["checkpoint"] for j in jobs if j["id"]=="RSobs_primary_K10_aligned")
    with threadpool_limits(limits=1):
        screen=[group(e,arch,a.output,32,r,"development",sources,ck,False) for r in RATIOS]
        active=[v["ratio"] for v in screen if v["active"]]
        if active:
            studied=[group(e,arch,a.output,128,r,"new_active",sources,ck,True) for r in active]
        else:
            studied=[group(e,arch,a.output,32,r,"development",sources,ck,True) for r in RATIOS]
    save_json(a.output/"summary.json",dict(screen=screen,followup=studied,design_sha256=sha(d),device=dev[2],
      interpretation="A feasible trajectory is a witness. The best offline cost found is not a certified lower bound."))


if __name__=="__main__":
    main()
