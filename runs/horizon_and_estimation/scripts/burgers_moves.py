"""Continuous single-move operator search and two-block reference search for Burgers."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from burgers_continuation import Stream,as_gpu,feedback,field_components,gain_matrices,step
from burgers_model_policy import prolong,rate
from heldout_observer import device_status,load_observer,save_json,sha
from low_viscosity_resolution import layout


def features(u):
    a,b=u.unbind(-1);one=torch.ones_like(a)
    return torch.stack([one,a,b,a*a,a*b,b*b],-1)


def coefficient_tensor(model,o,x,tau,h,device):
    sample=torch.tensor([[0,0],[1,0],[-1,0],[0,1],[0,-1],[1,1]],device=device,dtype=torch.float32)
    count=o["previous_applied_action"].shape[0]
    field=prolong(model(o,sample.expand(count,-1,-1),x,tau)[:,:,:h]).to(torch.float64).flatten(2)
    f0=field[:,0];a=(field[:,1]-field[:,2])*.5;b=(field[:,3]-field[:,4])*.5
    aa=(field[:,1]+field[:,2])*.5-f0;bb=(field[:,3]+field[:,4])*.5-f0
    ab=field[:,5]-f0-a-b-aa-bb
    return torch.stack([f0,a,b,aa,ab,bb],dim=1)


def polynomial_minimum(C,previous,starts,h,original,iterations=40):
    lo=torch.maximum(previous-.15,-torch.ones_like(previous));hi=torch.minimum(previous+.15,torch.ones_like(previous))
    bounds=torch.maximum(abs(lo),abs(hi));ma,mb=bounds[:,0,None],bounds[:,1,None]
    AC=C.abs();one=torch.ones_like(ma);power=torch.cat([one,ma,mb,ma**2,ma*mb,mb**2],1)
    field_max=(AC*power[:,:,None]).sum(1)
    grad_sq=(AC[:,1]+2*ma*AC[:,3]+mb*AC[:,4]).square()+(AC[:,2]+ma*AC[:,4]+2*mb*AC[:,5]).square()
    hess=torch.sqrt(4*AC[:,3].square()+2*AC[:,4].square()+4*AC[:,5].square())
    weight=.05 if original else .05/h
    upper=2*(grad_sq+field_max*hess).mean(1)+20*((field_max>1.2)*grad_sq+(field_max-1.2).clamp_min(0)*hess).mean(1)+.02+2*weight
    gram=C@C.transpose(1,2)/C.shape[-1]
    active=torch.nonzero((field_max>1.2).any(1),as_tuple=False).flatten()
    def evaluate(pos):
        phi=features(pos);cross=phi@gram
        score=(cross*phi).sum(-1)+.01*pos.square().sum(-1)+weight*(pos-previous[:,None]).square().sum(-1)
        partial=2*cross
        for j in active.tolist():
            # The analytic field envelope removes exact zero-penalty coordinates.
            mask=field_max[j]>1.2;matrix=C[j,:,mask]
            field=phi[j]@matrix
            hinge=torch.sign(field)*(field.abs()-1.2).clamp_min(0)
            score[j]+=10*hinge.square().sum(-1)/C.shape[-1]
            partial[j]+=20*(hinge@matrix.T)/C.shape[-1]
        a,b=pos.unbind(-1)
        grad=torch.stack([partial[:,:,1]+2*a*partial[:,:,3]+b*partial[:,:,4],
                          partial[:,:,2]+a*partial[:,:,4]+2*b*partial[:,:,5]],-1)
        grad+=.02*pos+2*weight*(pos-previous[:,None])
        return score,grad
    u=starts.clone();bestscore,_=evaluate(u);best=u.clone()
    for _ in range(iterations):
        _,g=evaluate(u);new=torch.minimum(torch.maximum(u-g/upper[:,None,None],lo[:,None]),hi[:,None])
        if torch.max(abs(new-u)).item()<1.e-9:
            break
        u=new
        val,_=evaluate(u);changed=val<bestscore
        best=torch.where(changed[:,:,None],u,best);bestscore=torch.minimum(bestscore,val)
    ix=bestscore.argmin(1)
    return best[torch.arange(len(u),device=u.device),ix]


def continuous(e,model,o,nom,prev,x,tau,h,original):
    v=as_gpu(prev);B=len(prev);device=v.device;low=(v-.15).clamp_min(-1);hi=(v+.15).clamp_max(1)
    axis=torch.linspace(0,1,41,device=device,dtype=torch.float64)
    coordinates=torch.stack(torch.meshgrid(axis,axis,indexing="ij"),dim=-1).reshape(1,-1,2)
    mesh=low[:,None,:]+coordinates*(hi-low)[:,None,:]
    cmd=as_gpu(np.stack([e.candidates("burgers",a.astype(np.float32),b.astype(np.float32),50) for a,b in zip(prev,nom)]))
    C=coefficient_tensor(model,o,x,tau,h,device)
    best=polynomial_minimum(C,v,torch.cat([mesh,cmd],1),h,original)
    compares=torch.cat([cmd,best[:,None,:]],1)
    # Select using the actual FP32 operator, including its hinge scores, after local refinement.
    pred=prolong(model(o,compares.float(),x,tau)[:,:,:h]).to(torch.float64)
    scores=rate(pred,compares,v,original);ii=scores.argmin(1);idx=torch.arange(B,device=device)
    difference=scores[idx,ii]-scores[:,:50].amin(1)
    if torch.any(difference>0):
        raise ValueError("Refinement returned a worse original-model score than K=50")
    field_error=(features(compares)@C-pred.flatten(2)).abs().amax((1,2))
    return compares[idx,ii],difference.cpu().numpy(),field_error.cpu().numpy()


def offsets(previous):
    x=torch.tensor([(a,b) for a in (-.15,0,.15) for b in (-.15,0,.15)],device=previous.device,dtype=torch.float64)
    return (previous[...,None,:]+x).clamp(-1,1)


def two_blocks(q,previous,mat,nominal,solver,h):
    B=len(q);split=min(4,h);first=offsets(previous);second=offsets(first)
    first=first[:,:,None,:].expand(-1,-1,9,-1).reshape(B,81,2)
    second=second.reshape(B,81,2)
    cmd=as_gpu(nominal)[:,None,:]
    solver.q.copy_(q[:,None,:]);last=previous[:,None,:].expand(-1,83,-1)
    initial=torch.cat([first,cmd,cmd],1);total=torch.zeros((B,83),device=q.device,dtype=torch.float64)
    for j in range(h):
        if j==0:
            u=initial
        elif j<split:
            u=torch.cat([first,cmd,feedback(solver.q[:,-1:,:],last[:,-1:,:],mat)],1)
        else:
            u=torch.cat([second,cmd,last[:,-1:,:]],1)
        field=step(solver,u);total+=field_components(field,u,last).sum(-1);last=u
    pick=total.argmin(1)
    return initial[torch.arange(B,device=q.device),pick],pick.cpu().numpy()


@torch.inference_mode()
def run(e,data,ix,arm,model,batch,mode):
    allrows=[];device=torch.device("cuda");x,tau=e._grid("burgers",device)
    field_grid=torch.arange(256,dtype=torch.float32,device=device)/256
    for lo in range(0,len(ix),batch):
        sl=ix[lo:lo+batch];ids=data["parent_id"][sl].astype(str);nu=data["nu"][sl].astype(float);B=len(ids)
        stream=Stream(e,ids,data["role"][sl].astype(str),layout(nu));plant=e.BurgersHorizonCUDA(nu,1)
        bank=e.BurgersHorizonCUDA(nu,83) if arm.startswith("two") else None
        mats=as_gpu(gain_matrices(nu));q=as_gpu(data["state_true"][sl,0]);prev=np.zeros((B,2))
        pulse=as_gpu(np.stack([v if (v:=e.truth_pulse(int(s))) is not None else np.zeros(256) for s in data["disturbance_seed"][sl]]))[:,None,:]
        comps=np.zeros((B,4));acts=np.zeros((B,200,2));detail=np.full((B,200,2),np.nan);selection=np.full((B,200),-1,np.int16)
        for t in range(200):
            obs,nom=stream.observe(q.cpu().numpy(),t,prev);h=min(8,200-t)
            if arm=="continuous":
                u,diff,error=continuous(e,model,e.observation_batch(obs),nom,prev,x,tau,h,mode=="original")
                detail[:,t,0]=diff;detail[:,t,1]=error
            else:
                initial=q if arm=="two_true" else model.predict_initial(e.observation_batch(obs),field_grid).to(torch.float64)
                u,selection[:,t]=two_blocks(initial,as_gpu(prev),mats,nom,bank,h)
            plant.q.copy_(q[:,None,:]);q=step(plant,u[:,None,:],pulse if t==100 else None)[:,0].clone()
            comps+=field_components(q,u,as_gpu(prev)).cpu().numpy()
            prev=u.cpu().numpy();acts[:,t]=prev
            for j in range(B):
                stream.actions[j].append(prev[j].copy())
        allrows.append(dict(parent_id=ids,episode_cost=comps.sum(1),components=comps,action=acts,continuous_score_checks=detail,index=selection))
    return {k:np.concatenate([v[k] for v in allrows]) for k in allrows[0]}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("output",type=Path);ap.add_argument("--batch",type=int,default=16)
    a=ap.parse_args();arch=a.archive.resolve();root=arch.parents[1];sys.path.insert(0,str(arch/"scripts"));import evaluation_v2 as e
    dev,active=device_status()
    if active:
        raise RuntimeError("Requested H200 already has a compute process")
    a.output.mkdir(parents=True,exist_ok=True);src=e.legacy.source_for("burgers")
    with np.load(src,allow_pickle=False) as z:
        data={k:z[k] for k in ("parent_id","nu","role","disturbance_seed")};data["state_true"]=z["state_true"][:,:1]
    ix=np.argsort(data["parent_id"].astype(str),kind="stable")[:128]
    jobs=json.loads((arch/"config/control_protocol.json").read_text())["jobs"]
    sources={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("burgers_model_policy.py"),Path(__file__).with_name("burgers_continuation.py"),Path(e.__file__))}
    roster=[("continuous",mode,s) for mode in ("normalized","original") for s in (11,23,37)]+[(m,"normalized",None) for m in ("two_true","two_learned")]
    with threadpool_limits(limits=1):
        for arm,mode,s in roster:
            cp=root/next(j["checkpoint"] for j in jobs if j["pde"]=="burgers" and j["predictor"]=="P" and j.get("seed")==s) if s else root/next(j["checkpoint"] for j in jobs if j["id"]=="RSobs_primary_K10_aligned") if arm=="two_learned" else None
            cell=dict(arm=arm,mode=mode,seed=s,checkpoint_sha256=sha(cp) if cp else None,population_sha256=sha(src),sources=sources,batch=a.batch)
            label=f"{arm}_{mode}_s{s}";out=a.output/(label+".npz");meta=out.with_suffix(".json")
            if meta.exists():
                rec=json.loads(meta.read_text());assert rec["cell"]==cell and rec["sha256"]==sha(out)
                continue
            model=e.load_controller("P","burgers",s,cp,torch.device("cuda")) if s else load_observer(e,cp,"burgers","cuda") if cp else None
            start=time.perf_counter();rows=run(e,data,ix,arm,model,a.batch,mode)
            tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**rows);os.replace(tmp,out)
            save_json(meta,{"cell":cell,"sha256":sha(out),"seconds":time.perf_counter()-start,"device":dev[2],
                "two_baseline_entries":"Hold the causal B0 command, or start with that command then apply full-model B0 for the rest of the first block and hold its last value in the second."})
            print(label,"mean",rows["episode_cost"].mean(),flush=True)


if __name__=="__main__":
    main()
