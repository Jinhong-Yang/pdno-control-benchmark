"""Controlled perturbations of the initial state or operator forecast on Burgers."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from burgers_continuation import Stream,as_gpu,field_components,step
from heldout_observer import device_status,load_observer,save_json,sha
from low_viscosity_resolution import forecast,layout,spatial_grid,values


BETA=(0.,.25,.5,.75,1.,1.5,2.)
ALPHA=(0.,.5,1.,2.,4.)
SCORES=("original","normalized")
SEEDS=(11,23,37)
TIMES=(0,50,100,150,199)


def mix(ref,perturbed,dose):
    if dose==0.:
        return ref
    if dose==1.:
        return perturbed
    return ref+dose*(perturbed-ref)


def independent(path,commands,prev,mode):
    # Independent scalar per-action definition, evaluated on this field without requantization.
    h=path.shape[-2];scores=[]
    for row,x,p in zip(path,commands,prev):
        vals=[]
        for fields,a in zip(row,x):
            tracking=np.sum(fields*fields,dtype=float)/fields.size
            violation=10*np.linalg.norm(np.maximum(np.abs(fields)-1.2,0))**2/fields.size
            coef=.05 if mode=="original" else .05/h
            vals.append(tracking+violation+.01*np.dot(a,a)+coef*np.dot(a-p,a-p))
        scores.append(vals)
    return np.asarray(scores)


def diagnostics(truth,prediction,command):
    out=[]
    for r,p,u in zip(truth,prediction,command):
        _,ix=np.unique(u,axis=0,return_index=True);ix=np.sort(ix)
        rv=r[ix];pv=p[ix];order=np.argsort(rv,kind="stable");j=pv.argmin()
        margin=rv[order[1]]-rv[order[0]]
        span=np.ptp(pv-rv)
        if margin>span+1e-12 and j!=order[0]:
            raise ValueError("Shift-invariant margin bound failed")
        out.append([ix[j],rv[j]-rv[order[0]],j==order[0],margin,span])
    return np.asarray(out)


def actions(e,prev,nom):
    return np.stack([e.candidates("burgers",p.astype(np.float32),n.astype(np.float32),10) for p,n in zip(prev,nom)])


@torch.inference_mode()
def trajectory(e,data,observer,P,branch,dose,mode,batch,test_trace=None):
    ids=data["parent_id"];q=data["initial"].astype(float);nu=data["nu"].astype(float);n=len(ids)
    stream=Stream(e,ids,["locked_nominal"]*n,layout(nu))
    bank=e.BurgersHorizonCUDA(nu,10)
    plant=None if test_trace is not None else e.BurgersHorizonCUDA(nu,1)
    vgrid=torch.arange(256,device="cuda",dtype=torch.float32)/256
    x,tau=e._grid("burgers",torch.device("cuda"))
    seeds=data["disturbance_seed"]
    pulses=as_gpu(np.stack([v if (v:=e.truth_pulse(int(s))) is not None else np.zeros(256) for s in seeds]))
    prev=np.zeros((n,2));components=np.zeros((n,4));stats=np.zeros((n,200,8));cmdlog=np.zeros((n,200,2))
    idxlog=np.zeros((n,200),np.int8)
    audit=dict(snapshots=0,score_vectors=0,non_near_ties=0,mismatches=0,maximum_relative_error=0.)
    for t in range(200):
        if test_trace is not None:
            q=test_trace["state_true"][:,t];prev=test_trace["action_applied"][:,t-1] if t else np.zeros((n,2))
        obs,nom=stream.observe(q,t,prev);cmd=actions(e,prev,nom);h=min(8,200-t)
        if test_trace is not None and t not in TIMES:
            for i in range(n):
                stream.actions[i].append(test_trace["action_applied"][i,t].copy())
            continue
        o=e.observation_batch(obs);hat=observer.predict_initial(o,vgrid).cpu().numpy().astype(float)
        true_path=forecast(bank,q,cmd,h)
        if test_trace is not None:
            learned_ref=forecast(bank,hat,cmd,h)
            Pfields=P(o,torch.as_tensor(cmd,device="cuda"),x,tau).cpu().numpy().astype(float)[:,:,:h]
            base=spatial_grid(learned_ref,128)
            targets=(true_path,learned_ref,base,Pfields)
            built=(forecast(bank,mix(q,hat,0.),cmd,h),forecast(bank,mix(q,hat,1.),cmd,h),mix(base,Pfields,0.),mix(base,Pfields,1.))
            audit["snapshots"]+=n
            for yy,zz in zip(built,targets):
                if not np.array_equal(yy,zz):
                    raise ValueError("Field endpoint was altered")
                for kind in SCORES:
                    v=values(yy,cmd.astype(float),prev.astype(float),kind=="original")
                    ref=independent(zz,cmd.astype(float),prev.astype(float),kind)
                    err=np.linalg.norm(v-ref,axis=1)/np.maximum(np.linalg.norm(ref,axis=1),1.e-15)
                    audit["score_vectors"]+=n;audit["maximum_relative_error"]=max(audit["maximum_relative_error"],float(err.max()))
                    for vec,row,u in zip(v,ref,cmd):
                        _,ix=np.unique(u,axis=0,return_index=True);ix=np.sort(ix);p=np.sort(row[ix])
                        if p[1]-p[0]>=1.e-6*abs(p[0]):
                            audit["non_near_ties"]+=1;audit["mismatches"]+=int(np.argmin(vec[ix])!=np.argmin(row[ix]))
            for i in range(n):
                stream.actions[i].append(test_trace["action_applied"][i,t].copy())
            continue
        if branch=="state":
            base=true_path;pred=base if dose==0 else forecast(bank,mix(q,hat,dose),cmd,h)
        else:
            base=spatial_grid(forecast(bank,hat,cmd,h),128)
            true_path=spatial_grid(true_path,128)
            pred=base if dose==0 else mix(base,P(o,torch.as_tensor(cmd,device="cuda"),x,tau).cpu().numpy().astype(float)[:,:,:h],dose)
        truthval=values(true_path,cmd.astype(float),prev.astype(float),mode=="original")
        predval=truthval if branch=="state" and dose==0 else values(pred,cmd.astype(float),prev.astype(float),mode=="original")
        metric=diagnostics(truthval,predval,cmd);idx=metric[:,0].astype(int);u=cmd[np.arange(n),idx]
        stats[:,t,0]=np.sum((pred-base)**2,axis=(1,2,3));stats[:,t,1]=np.sum(base**2,axis=(1,2,3))
        stats[:,t,2:6]=metric[:,1:];stats[:,t,7]=np.any(np.abs(pred)>1.2,axis=(1,2,3))
        plant.q.copy_(as_gpu(q)[:,None,:])
        new=step(plant,as_gpu(u)[:,None,:],pulses[:,None,:] if t==100 else None)[:,0].cpu().numpy().copy()
        components+=field_components(as_gpu(new),as_gpu(u),as_gpu(prev)).cpu().numpy()
        cmdlog[:,t]=u;idxlog[:,t]=idx;q=new;prev=u
        for i in range(n):
            stream.actions[i].append(u[i].copy())
    if test_trace is not None:
        return audit
    return dict(parent_id=ids,episode_cost=components.sum(1),components=components,diagnostics=stats,actions=cmdlog,selection=idxlog)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("trace",type=Path);ap.add_argument("--batch",type=int,default=32);a=ap.parse_args()
    archive=a.archive.resolve();root=archive.parents[1];sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    dev,active=device_status()
    if active:
        raise RuntimeError("The specified H200 is already occupied")
    jobs=json.loads((archive/"config/control_protocol.json").read_text())["jobs"]
    obsfile=root/next(j["checkpoint"] for j in jobs if j["id"]=="RSobs_primary_K10_aligned")
    cks={s:root/next(j["checkpoint"] for j in jobs if j["pde"]=="burgers" and j["predictor"]=="P" and j.get("seed")==s) for s in SEEDS}
    source=e.legacy.source_for("burgers");target=a.run/"results/burgers_error_dose";target.mkdir(parents=True,exist_ok=True)
    with np.load(source,allow_pickle=False) as z:
        ix=np.argsort(z["parent_id"].astype(str),kind="stable")[:128]
        data={k:z[k][ix] for k in ("parent_id","nu","disturbance_seed")};data["initial"]=z["state_true"][ix,0]
    hsrc={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("burgers_continuation.py"),Path(__file__).with_name("low_viscosity_resolution.py"),Path(e.__file__),Path(e.legacy.__file__),Path(sys.modules[e.BurgersHorizonCUDA.__module__].__file__))}
    with np.load(a.trace,allow_pickle=False) as z:
        ix=np.argsort(z["parent_id"].astype(str),kind="stable")
        assert np.array_equal(z["parent_id"][ix],data["parent_id"])
        trace={k:z[k][ix] for k in ("state_true","action_applied")}
    common=dict(source_sha256=hsrc,population_sha256=sha(source),model_sha256={str(k):sha(v) for k,v in cks.items()},
                observer_sha256=sha(obsfile),trace_sha256=sha(a.trace),n=128,batch=a.batch)
    observer=load_observer(e,obsfile,"burgers","cuda")
    models={s:e.load_controller("P","burgers",s,c,torch.device("cuda")) for s,c in cks.items()}
    chk=target/"endpoint_audit.json";slices=[slice(i,i+a.batch) for i in range(0,128,a.batch)]
    subset=lambda d,sl:{k:v[sl] for k,v in d.items()}
    with threadpool_limits(limits=1):
        if not chk.exists():
            rows=[trajectory(e,subset(data,sl),observer,models[23],"state",1.,"original",a.batch,subset(trace,sl)) for sl in slices]
            rec={k:sum(v[k] for v in rows) for k in ("snapshots","score_vectors","non_near_ties","mismatches")}
            rec["maximum_relative_error"]=max(v["maximum_relative_error"] for v in rows)
            rec["passed"]=rec["maximum_relative_error"]<=1.e-6 and rec["mismatches"]==0
            save_json(chk,dict(rec,identity=common))
        audit=json.loads(chk.read_text());assert audit["identity"]==common and audit["passed"]
        roster=[("state",v,m,23) for v in BETA for m in SCORES]+[("operator",v,m,s) for v in ALPHA for m in SCORES for s in SEEDS]
        for branch,dose,mode,seed in roster:
            label=f"{branch}_{dose:g}_{mode}_s{seed}".replace(".","p");out=target/(label+".npz");meta=out.with_suffix(".json")
            ident=dict(common,branch=branch,dose=dose,score=mode,seed=seed)
            if meta.exists():
                old=json.loads(meta.read_text());assert old["identity"]==ident and old["result_sha256"]==sha(out)
                continue
            start=time.perf_counter()
            rows=[trajectory(e,subset(data,sl),observer,models[seed],branch,dose,mode,a.batch) for sl in slices]
            tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**{k:np.concatenate([row[k] for row in rows]) for k in rows[0]});os.replace(tmp,out)
            save_json(meta,{"identity":ident,"result_sha256":sha(out),"seconds":time.perf_counter()-start,
                      "regret":"mean horizon reference score", "grid":"256 for state interpolation; 128 for operator interpolation","device":dev[2]})
            print("Burgers error dose",label,flush=True)


if __name__=="__main__":
    main()
