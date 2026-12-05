"""Run the prespecified selection comparison for all three P families on one CPU arithmetic path."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.fft import rfft, irfft
import torch
from threadpoolctl import threadpool_limits

from burgers_continuation import Stream
from burgers_model_policy import prolong, rate
from fitted_policy_development import candidates
from heldout_observer import save_json, sha
from low_viscosity_resolution import layout


class Plant:
    def __init__(self,nu,n=256):
        from pdno.data.generate import _periodic_actuators
        self.basis=_periodic_actuators(n);self.dt=.00025
        freq=np.fft.rfftfreq(n,d=1/n);wave=2*np.pi*freq
        self.derivative=-1j*wave;self.derivative[freq>n/3]=0.
        self.diffusion=np.exp(-.5*self.dt*np.asarray(nu)[:,None]*wave**2)

    def advance(self,q,action,extra):
        dt=self.dt;force=action@self.basis+extra
        def conv(x):
            return irfft(self.derivative*rfft(.5*x*x,axis=-1),axis=-1)+force
        def diffuse(x):
            return irfft(self.diffusion*rfft(x,axis=-1),axis=-1)
        for _ in range(80):
            half=diffuse(q);k1=conv(half);k2=conv(half+.5*dt*k1);k3=conv(half+.5*dt*k2);k4=conv(half+dt*k3)
            q=diffuse(half+(dt/6)*(k1+2*k2+2*k3+k4))
        return q


def numerical_check():
    from pdno.physics.burgers import burgers_imex_split_step
    x=np.arange(256)/256
    init=np.stack([.5*np.sin(2*np.pi*x)+.16*np.cos(6*np.pi*x),.4*np.cos(4*np.pi*x)])
    nu=np.array([.005,.031]);u=np.array([[.13,-.25],[-.23,.15]])
    p=Plant(nu);pulse=np.stack([.03*np.cos(4*np.pi*x),.02*np.sin(8*np.pi*x)])
    q=p.advance(init,u,pulse);ref=init.copy()
    for i in range(2):
        force=u[i]@p.basis+pulse[i]
        for j in range(80):ref[i]=burgers_imex_split_step(ref[i],nu[i],p.dt,force)
    err=float(np.max(abs(q-ref)))
    if err>1e-11:raise ValueError(("Burgers CPU full-step mismatch",err))
    return err


@torch.inference_mode()
def closed_loop(e,model,data,ix,steps=200):
    ids=data["parent_id"][ix].astype(str);nu=data["nu"][ix].astype(float)
    q=data["state_true"][ix,0].astype(float);b=len(ix);p=Plant(nu);prev=np.zeros((b,2))
    stream=Stream(e,ids,data["role"][ix].astype(str),layout(nu))
    x,tau=e._grid("burgers",torch.device("cpu"));zero=np.zeros_like(q)
    pulse=np.stack([v if (v:=e.truth_pulse(int(s))) is not None else np.zeros(256) for s in data["disturbance_seed"][ix]])
    cost=np.zeros((b,4));actions=np.zeros((b,steps,2));chosen=np.zeros((b,steps),np.int16)
    for t in range(steps):
        h=min(8,200-t);observed,nominal=stream.observe(q,t,prev)
        obs={k:torch.as_tensor(np.stack([z[k] for z in observed])) for k in e.OBS_KEYS}
        commands=np.stack([e.candidates("burgers",v.astype(np.float32),a.astype(np.float32),10) for v,a in zip(prev,nominal)])
        cmd=torch.as_tensor(commands);fields=prolong(model(obs,cmd,x,tau)[:,:,:h]).to(torch.float64)
        score=rate(fields,cmd.double(),torch.as_tensor(prev),False)
        index=score.argmin(1).numpy();u=commands[np.arange(b),index].astype(float)
        q=p.advance(q,u,pulse if t==100 else zero)
        excess=np.maximum(abs(q)-1.2,0.)
        cost+=np.column_stack([(q*q).mean(1),.01*(u*u).sum(1),.05*((u-prev)**2).sum(1),10*(excess**2).mean(1)])
        prev=u;actions[:,t]=u;chosen[:,t]=index
        for i in range(b):stream.actions[i].append(u[i].copy())
    return dict(parent_id=ids,episode_cost=cost.sum(1),components=cost,actions=actions,selected_index=chosen)


def worker(job):
    archive,run,family,method,seed,cp,expected,src,sources,n,batch=job
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    folder=run/"results/fitted_selection_cpu/burgers";folder.mkdir(exist_ok=True,parents=True)
    f=folder/f"{family}_P_s{seed}_k10.npz";m=f.with_suffix(".json")
    ident=dict(family=family,seed=seed,cell=dict(kind="P",K=10,H=8,scale="normalized",ending="none",penalty=10),
               code_sha256=sources,checkpoint_sha256=expected,population_sha256=sha(src),n=n,batch=batch)
    if sha(cp)!=expected:raise ValueError(cp)
    if m.exists():
        old=json.loads(m.read_text())
        if old["identity"]!=ident or old["result_sha256"]!=sha(f):raise ValueError(f)
        return family,seed,"verified"
    with np.load(src,allow_pickle=False) as z:
        data={k:z[k] for k in ("parent_id","nu","role","disturbance_seed")};data["state_true"]=z["state_true"][:,:1]
    ix=np.argsort(data["parent_id"].astype(str),kind="stable")[:n]
    with threadpool_limits(limits=1):
        check=numerical_check();model=e.load_controller("P","burgers",seed,cp,torch.device("cpu"))
        start=time.perf_counter()
        chunks=[closed_loop(e,model,data,ix[j:j+batch]) for j in range(0,n,batch)]
        rows={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
        if not np.array_equal(rows["parent_id"],data["parent_id"][ix].astype(str)) or not np.all(np.isfinite(rows["episode_cost"])):
            raise ValueError(f)
        tmp=f.with_suffix(".partial.npz");np.savez_compressed(tmp,**rows);os.replace(tmp,f)
        save_json(m,dict(identity=ident,result_sha256=sha(f),device="CPU",seconds=time.perf_counter()-start,
                         spectral_step_maximum_absolute_discrepancy=check))
    return family,seed,"complete"


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("--workers",type=int,default=2);a=ap.parse_args();archive=a.archive.resolve();run=a.run.resolve()
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    src=e.legacy.source_for("burgers");base=Path(__file__).parent
    pdno=archive.parents[1]/"runs/operator_models/src/pdno"
    sources={p.name:sha(p) for p in [Path(__file__),Path(e.__file__),Path(e.legacy.__file__),base/"burgers_model_policy.py",
                 base/"burgers_continuation.py",base/"low_viscosity_resolution.py",pdno/"data/generate.py",pdno/"physics/burgers.py"]}
    cs=[v for v in candidates(archive,run,"burgers","normalized") if v[1]=="P"]
    cfg=dict(system="burgers",unit="128 fixed development parents, averaged within parent over seeds 11,23,37",
             families=["original","adaptive","normalized_fit"],criterion="Minimum mean episode cost, K=10 H=8 normalized, ties in the preceding order.",
             device="CPU for every candidate family; H200 training is fixed.",
             sources=sources,batch=32,population_sha256=sha(src))
    d=run/"results/fitted_selection_cpu";d.mkdir(parents=True,exist_ok=True);lock=d/"design.json"
    if lock.exists():
        if json.loads(lock.read_text())!=cfg:raise ValueError("Selection design changed")
    else:save_json(lock,cfg)
    jobs=[(archive,run,*v,src,sources,128,32) for v in cs]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(worker,jobs):print(*row,flush=True)


if __name__=="__main__":main()
