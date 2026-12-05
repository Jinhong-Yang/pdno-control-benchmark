"""FP64 full-grid Burgers planning with causal observations and finite continuation."""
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

from heldout_observer import device_status,load_observer,sha,save_json


def gain_matrices(nu,n=256):
    from pdno.controllers.linear import _basis,_burgers_gain
    basis=_basis("burgers",np.arange(n)/n,7)
    inverse=np.linalg.solve(basis.T@basis+1.e-3*np.eye(15),basis.T)[1:]
    return np.stack([_burgers_gain(float(v))@inverse for v in nu])


def as_gpu(x):
    return torch.as_tensor(x,dtype=torch.float64,device="cuda")


def feedback(q,prev,mat):
    raw=-(q@mat.transpose(1,2))
    return torch.maximum(torch.minimum(raw,torch.minimum(prev+.15,torch.ones_like(prev))),
                         torch.maximum(prev-.15,-torch.ones_like(prev)))


def field_components(q,u,prev):
    return torch.stack([q.square().mean(-1),.01*u.square().sum(-1),.05*(u-prev).square().sum(-1),
                         10*(q.abs()-1.2).clamp_min(0).square().mean(-1)],dim=-1)


def step(bank,action,extra=None):
    bank.force.copy_(action@bank.basis)
    if extra is not None:
        bank.force.add_(extra)
    bank.graph.replay()
    return bank.q


def score(bank,initial,previous,commands,holds,h,steps,mat,original,carry_unavailable):
    bank.q.copy_(initial[:,None])
    cost=torch.zeros_like(holds,dtype=torch.float64)
    last=previous[:,None,:].expand_as(commands)
    first=None
    for j in range(steps):
        if j<h:
            u=torch.where((j<holds)[:,:,None],commands,feedback(bank.q,last,mat))
        else:
            u=feedback(bank.q,last,mat)
        if j==0:
            first=u.clone()
            if original:
                cost=cost+.05*(h-1)*(first-last).square().sum(-1)
        q=step(bank,u)
        cost=cost+field_components(q,u,last).sum(-1)
        last=u
    if carry_unavailable:
        cost[:,-1]=float("inf")
    return cost,first


def grids(previous,nominal):
    offsets=np.array([(a,b) for a in (-.15,0,.15) for b in (-.15,0,.15)])
    off=np.clip(previous[:,None]+offsets,-1,1)
    return np.concatenate((off,nominal[:,None]),axis=1)


def chosen_type(u,previous,nominal,commands,index):
    classes=np.where(index==10,3,4)
    offset=np.any(np.max(np.abs(commands[:,:9]-u[:,None]),axis=2)<=1e-7,axis=1)
    classes[offset]=0
    classes[np.max(abs(u-previous),axis=1)<=1e-7]=1
    classes[np.max(abs(u-nominal),axis=1)<=1e-7]=2
    return classes


class Stream:
    def __init__(self,e,ids,roles,material):
        self.e=e;self.B=len(ids);self.material=material;self.goal=np.zeros(256,np.float32)
        self.schedules=[e._schedule(pid,200,role=="locked_delay_dropout") for pid,role in zip(ids,roles)]
        self.sensors=np.zeros((self.B,200,16),np.float32);self.images=[[None]*200 for _ in ids]
        self.actions=[[] for _ in ids]

    def observe(self,q,t,previous,tuned=None):
        obs=[];nominal=[];e=self.e
        for i,c in enumerate(self.schedules):
            self.sensors[i,t]=e._sensor_at(q[i],"burgers",c["sensor_noise"][t])
            if not c["image_drop"][t]:
                self.images[i][t]=e._image_at(q[i],"burgers",c,t)
            o,_=e._obs_for_tick(self.actions[i],t,"burgers",self.material[i],self.goal,c,self.sensors[i],self.images[i])
            obs.append(o)
            if tuned:
                nominal.append(e.tuned_b0(o,"burgers",previous[i],modes=tuned["modes"],input_weight=tuned["input_weight"]))
            else:
                nominal.append(e.nominal_lqr_action(o,"burgers",previous[i]))
        return obs,np.array(nominal,dtype=np.float64)

    def filter_state(self,filters,t,previous):
        output=[]
        for i,f in enumerate(filters):
            stamp=self.schedules[i]["sensor_capture"][t]
            mask=stamp>=0;idx=np.flatnonzero(mask)
            y=np.zeros(16);y[idx]=self.sensors[i,stamp[idx],idx]
            output.append(f.update(t,y,stamp,mask,previous[i]))
        return np.stack(output)


def configurations():
    roster=[(x,"realized","none",8) for x in ("B0-true","B0","B0-tuned","zero","fixed_command")]
    for h in (8,4,16):
        for remedy in ("none","continuation","remainder"):
            for predictor in ("RS-true","RS-learned"):
                for scale in ("normalized","original"):
                    roster.append((predictor,scale,remedy,h))
    roster+= [(k,"normalized","none",8) for k in ("RS-filter","B0-filter","RS-filter16","B0-filter16")]
    return roster


@torch.no_grad()
def episode(e,d,indices,observer,condition,tuning,filter_variance,ticks,episode_end):
    predictor,scaling,remedy,H=condition
    ids=d["parent_id"][indices].astype(str);nu=d["nu"][indices].astype(float)
    mats=np.stack([np.array([v,-1,1,.15,.02,.16,1.2,128],np.float32) for v in nu])
    projection=as_gpu(gain_matrices(mats[:,0]))
    plant=e.BurgersHorizonCUDA(nu,1)
    is_base=predictor.startswith("B0") or predictor in ("zero","fixed_command")
    carry_mode=remedy=="remainder";k=12 if carry_mode else 10
    planner=None if is_base else e.BurgersHorizonCUDA(nu,k)
    q=as_gpu(d["state_true"][indices,0]);prev=as_gpu(np.zeros((len(ids),2)))
    stream=Stream(e,ids,d["role"][indices].astype(str),mats)
    pulses=[e.truth_pulse(int(d["disturbance_seed"][i])) for i in indices]
    pulse=as_gpu(np.stack([p if p is not None else np.zeros(256) for p in pulses]))
    zgrid=torch.arange(256,device="cuda",dtype=torch.float32)/256
    B=len(ids);batch=torch.arange(B,device="cuda");carry=np.zeros((B,2));left=np.zeros(B,int)
    components=np.zeros((B,ticks,4));actions=np.zeros((B,ticks,2));choices=np.full((B,ticks),-1,np.int16)
    category=np.empty((B,ticks),np.int8);sel_score=np.full((B,ticks),np.nan)
    observed_errors=np.zeros((B,2));open_check=np.full(B,np.nan)
    if "filter" in predictor:
        from modal_estimator import ModalDynamics,FixedLagFilter
        order=16 if predictor.endswith("16") else 8
        filters=[FixedLagFilter(ModalDynamics("burgers",(v,),order),filter_variance) for v in nu]
    if not is_base and remedy!="none" and predictor=="RS-true":
        checker=e.BurgersHorizonCUDA(nu,1)
    for t in range(ticks):
        h=min(H,episode_end-t);q_np=q.cpu().numpy();last=prev.cpu().numpy()
        obs,nominal=stream.observe(q_np,t,last,tuning if predictor=="B0-tuned" else None)
        if predictor=="RS-learned":
            initial=observer.predict_initial(e.observation_batch(obs),zgrid).to(torch.float64)
        elif "filter" in predictor:
            initial=as_gpu(stream.filter_state(filters,t,last))
        else:
            initial=q
        observed_errors[:,0]+=((initial-q)**2).sum(-1).cpu().numpy()
        observed_errors[:,1]+=(q*q).sum(-1).cpu().numpy()
        cmd=grids(last,nominal)
        if is_base:
            if predictor in ("B0","B0-tuned"):
                u=as_gpu(nominal)
            elif predictor=="zero":
                u=torch.zeros_like(prev)
            elif predictor=="fixed_command":
                u=torch.minimum(prev+.15,torch.full_like(prev,.4))
            else:
                u=feedback(initial[:,None,:],prev[:,None,:],projection)[:,0]
            ix=np.full(B,9)
        else:
            if carry_mode:
                cmd=np.concatenate((cmd,last[:,None,:],carry[:,None,:]),axis=1)
            holds=np.full((B,k),h)
            if carry_mode:
                holds[:,10]=0;holds[:,11]=np.minimum(left,h)
            steps=h if remedy=="none" else episode_end-t
            v,first=score(planner,initial,prev,as_gpu(cmd),torch.as_tensor(holds,device="cuda"),
                          h,steps,projection,scaling=="original",carry_mode and t==0)
            pick=v.argmin(1);ix=pick.cpu().numpy();u=first[batch,pick]
            sel_score[:,t]=v[batch,pick].cpu().numpy()
            if t==0 and remedy!="none" and predictor=="RS-true":
                # Replay the actual initial command as an independent single-trajectory plan.
                checker.q.copy_(q[:,None,:]);last_check=prev[:,None,:]
                nom=as_gpu(nominal)[:,None,:];summed=torch.zeros(B,device="cuda",dtype=torch.float64)
                for j in range(episode_end):
                    uc=nom if j<h else feedback(checker.q,last_check,projection)
                    qq=step(checker,uc)
                    summed+=field_components(qq,uc,last_check)[:,0].sum(-1)
                    last_check=uc
                if scaling=="original":
                    summed+=.05*(h-1)*(nom[:,0]-prev).square().sum(-1)
                open_check=((summed-v[:,9]).abs()/summed.abs().clamp_min(1e-15)).cpu().numpy()
                if np.max(open_check)>1e-9:
                    raise ValueError(("Open-loop consistency",open_check.max()))
            carry=cmd[np.arange(B),ix].copy();left=np.maximum(holds[np.arange(B),ix]-1,0)
        plant.q.copy_(q[:,None,:])
        q=step(plant,u[:,None,:],pulse[:,None,:] if t==100 else None)[:,0].clone()
        components[:,t]=field_components(q,u,prev).cpu().numpy();u_np=u.cpu().numpy()
        choices[:,t]=ix;actions[:,t]=u_np;category[:,t]=chosen_type(u_np,last,nominal,cmd,ix)
        for i in range(B):
            stream.actions[i].append(u_np[i].copy())
        prev=u
    return {"parent_id":ids,"no_pulse":np.array([p is None for p in pulses]),"cost":components.sum((1,2)),
            "components":components.sum(1),"step_cost":components.sum(-1),"actions":actions,"action_class":category,
            "selected_index":choices,"selected_score":sel_score,"initial_openloop_relative_error":open_check,
            "state_error_and_energy":observed_errors}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path);ap.add_argument("output",type=Path)
    ap.add_argument("--smoke",action="store_true");ap.add_argument("--filter-selection",type=Path)
    ap.add_argument("--group",choices=("all","priority","filters"),default="all")
    ap.add_argument("--batch",type=int,default=32)
    a=ap.parse_args();archive=a.archive.resolve();root=archive.parents[1]
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    dev,active=device_status()
    if active:
        raise RuntimeError("The device is in use by another process")
    jobs=json.loads((archive/"config/control_protocol.json").read_text())["jobs"]
    checkpoint=root/next(c["checkpoint"] for c in jobs if c["pde"]=="burgers" and c["id"]=="RSobs_primary_K10_aligned")
    tuning=json.loads((archive/"evidence/heldout_policy.json").read_text())["B0_tuned"]["burgers"]
    population=e.legacy.source_for("burgers");base=e.legacy.source_for("burgers")
    observer=load_observer(e,checkpoint,"burgers","cuda")
    filter_var=None
    if a.filter_selection:
        filter_var=json.loads(a.filter_selection.read_text())["chosen_process_variance"]
    source={p.name:sha(p) for p in (Path(__file__),Path(e.legacy.__file__),Path(__file__).with_name("heldout_observer.py"),
           Path(e.__file__),Path(sys.modules[e.BurgersHorizonCUDA.__module__].__file__))}
    with np.load(population,allow_pickle=False) as z:
        d={k:z[k] for k in ("parent_id","state_true","nu","role","disturbance_seed")}
    ids=np.argsort(d["parent_id"].astype(str),kind="stable")[:128]
    roster=configurations()
    if a.group=="priority":
        roster=[c for c in roster if c[0] in ("B0-true","B0","RS-true","RS-learned") and c[3]==8]
    if a.group=="filters":
        roster=[c for c in roster if "filter" in c[0]]
    if not a.filter_selection:
        roster=[c for c in roster if "filter" not in c[0]]
    if a.smoke:
        ids=ids[:3]
        roster=[("B0-true","realized","none",8),("RS-true","normalized","remainder",8)]
    target=a.output.resolve();target.mkdir(parents=True,exist_ok=True)
    n=12 if a.smoke else 200
    with threadpool_limits(limits=1):
        for condition in roster:
            label="_".join(map(str,condition));out=target/(label+".npz");meta=out.with_suffix(".json")
            identity={"condition":list(condition),"smoke":a.smoke,"episode_end":n,"subjects":len(ids),"batch":a.batch,
                      "sources":source,"population_sha256":sha(population),"checkpoint_sha256":sha(checkpoint),
                      "filter_sha256":sha(a.filter_selection) if a.filter_selection else None}
            if meta.exists():
                old=json.loads(meta.read_text());assert old["identity"]==identity and old["result_sha256"]==sha(out)
                continue
            start=time.perf_counter()
            chunks=[episode(e,d,ids[j:j+a.batch],observer,condition,tuning,filter_var,n,n) for j in range(0,len(ids),a.batch)]
            totals={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
            checked={}
            if condition[:3]==("RS-true","normalized","remainder"):
                basefile=target/"B0-true_realized_none_8.npz"
                with np.load(basefile,allow_pickle=False) as z:
                    assert np.array_equal(z["parent_id"],totals["parent_id"])
                    ix=totals["no_pulse"] if n>100 else np.ones(len(ids),bool)
                    qv=totals["selected_score"]
                    slack=np.concatenate([qv[:,1:],np.zeros((len(ids),1))],axis=1)-qv+totals["step_cost"]-1e-9*abs(qv)
                    gap=totals["cost"]-z["cost"]*(1+1e-6)
                    assert np.max(slack[ix])<=0 and np.max(gap[ix])<=0
                    checked={"exact_parents":int(ix.sum()),"max_Bellman_slack":float(np.max(slack[ix])),
                             "max_cost_slack":float(np.max(gap[ix]))}
            tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**totals);os.replace(tmp,out)
            save_json(meta,{"identity":identity,"result_sha256":sha(out),"device":dev[2],"seconds":time.perf_counter()-start,
                       "checks":checked,"goal":"identically zero","fixed_command":"ramp to 0.4 under the original Burgers slew limit, starting from zero"})
            print(label,"cases",len(ids),"seconds",round(time.perf_counter()-start,2),checked,flush=True)


if __name__=="__main__":
    main()
