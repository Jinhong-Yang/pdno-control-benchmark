"""Evaluate fixed learned Burgers forecasts on the common plant grid and finite episode."""
import numpy as np
import torch

from burgers_continuation import Stream,as_gpu,field_components,step
from low_viscosity_resolution import layout


def prolong(fields,n=256):
    m=fields.shape[-1]
    if m==n:
        return fields
    if 2*m!=n:
        raise ValueError("Expected the frozen 128 to 256 periodic linear map")
    out=torch.empty((*fields.shape[:-1],n),device=fields.device,dtype=fields.dtype)
    out[...,::2]=fields;out[...,1::2]=.5*(fields+torch.roll(fields,-1,dims=-1))
    return out


def rate(fields,cmd,prev,original,limit=1.2,weight=10.):
    h=fields.shape[-2]
    return fields.square().mean((-2,-1))+weight*(fields.abs()-limit).clamp_min(0).square().mean((-2,-1))+.01*cmd.square().sum(-1)+(.05 if original else .05/h)*(cmd-prev[:,None,:]).square().sum(-1)


@torch.inference_mode()
def model_episodes(e,data,indices,model,cell,batch):
    records=[];K=cell["K"];device=torch.device("cuda");x,tau=e._grid("burgers",device)
    for start in range(0,len(indices),batch):
        ix=indices[start:start+batch];n=len(ix)
        ids=data["parent_id"][ix].astype(str);nu=data["nu"][ix].astype(float);roles=data["role"][ix].astype(str)
        stream=Stream(e,ids,roles,layout(nu));plant=e.BurgersHorizonCUDA(nu,1)
        q=as_gpu(data["state_true"][ix,0]);prev=np.zeros((n,2));rows=torch.arange(n,device="cuda")
        pulses=as_gpu(np.stack([v if (v:=e.truth_pulse(int(s))) is not None else np.zeros(256) for s in data["disturbance_seed"][ix]]))[:,None,:]
        sumcost=np.zeros((n,4));acts=np.zeros((n,200,2));choices=np.zeros((n,200),np.int16)
        clearance=np.full(n,np.inf);events=np.zeros(n,int)
        for t in range(200):
            h=min(8,200-t)
            obs,nom=stream.observe(q.cpu().numpy(),t,prev)
            commands=np.stack([e.candidates("burgers",p.astype(np.float32),a.astype(np.float32),K) for p,a in zip(prev,nom)])
            cmd=torch.as_tensor(commands,device=device)
            pred=prolong(model(e.observation_batch(obs),cmd,x,tau)[:,:,:h]).to(torch.float64)
            v=rate(pred,cmd.to(torch.float64),as_gpu(prev),cell["scale"]=="original")
            idx=v.argmin(1);u=cmd[rows,idx].to(torch.float64);ix_np=idx.cpu().numpy()
            plant.q.copy_(q[:,None,:]);q=step(plant,u[:,None,:],pulses if t==100 else None)[:,0].clone()
            sumcost+=field_components(q,u,as_gpu(prev)).cpu().numpy();margin=(1.2-q.abs().amax(1)).cpu().numpy()
            events+=margin<-1.e-7;clearance=np.minimum(clearance,margin)
            prev=u.cpu().numpy();acts[:,t]=prev;choices[:,t]=ix_np
            for j in range(n):
                stream.actions[j].append(prev[j].copy())
        records.append(dict(parent_id=ids,components=sumcost,episode_cost=sumcost.sum(1),actions=acts,selected_index=choices,
                            upper_distance=clearance,event_ticks=events))
    return {k:np.concatenate([v[k] for v in records]) for k in records[0]}
