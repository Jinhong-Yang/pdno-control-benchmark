"""Shared 256-point, finite-episode NH evaluation for learned and reference forecasts."""
from pathlib import Path

import numpy as np
import torch

from heat_error_dose import grid
from heat_rollout import HeatPlant,cost_components,planned_scores,plans
from heat_short_forecasts import continuation,rate_paths,reference
from modal_estimator import FixedLagFilter,ModalDynamics
from run_heat import Observations


class HeatScenario:
    def __init__(self,e,row,variance,filtering):
        from pdno.controllers.linear import _heat_gain
        self.pid=row["id"];self.p=HeatPlant(row["kappa"],row["decay"],row["bound"],_heat_gain)
        self.q=np.asarray(row["initial"],float).copy();self.prev=np.full(2,.4);self.goals=row["goals"]
        self.switch=row["switch"];self.terms=[self.p.goal_terms(g) for g in self.goals]
        mat=np.array([row["kappa"],row["decay"],0,1,.1,.02,.16,128],np.float32)
        self.stream=Observations(e,self.pid,mat,200,row["stress"])
        self.filter=FixedLagFilter(ModalDynamics("heat",(row["kappa"],row["decay"]),16),variance) if filtering else None

    def observe(self,e,t,kind,k,tune):
        self.goal_ix=int(self.switch>=0 and t>=self.switch);self.goal=self.goals[self.goal_ix]
        self.intercept,self.steady=self.terms[self.goal_ix]
        self.nominal,o=self.stream.at(self.q,t,self.goal,self.prev,self.p,self.intercept,kind in ("P","B4","learned"),
                modes=int(tune["modes"]) if kind=="B0-tuned" else 7,input_weight=float(tune["input_weight"]) if kind=="B0-tuned" else .1)
        if k==10:
            self.cmd=plans(self.prev,self.nominal,min(8,200-t),False,False,self.prev,-1)[0]
        else:
            self.cmd=e.candidates("heat",self.prev.astype(np.float32),self.nominal.astype(np.float32),k).astype(float)
        return o

    def estimated(self,t):
        st=self.stream.schedule["sensor_capture"][t];mask=st>=0;ii=np.flatnonzero(mask);x=np.zeros(16)
        x[ii]=self.stream.sensor[st[ii],ii]
        return self.filter.update(t,x,st,mask,self.prev)

    def choose(self,h,remaining,kind,scale,ending,weight,fields=None,state=None):
        if kind in ("B0","B0-tuned"):
            return self.nominal,-1
        if kind=="zero":
            return np.zeros(2),-1
        p=self.p;prior=self.q if state is None else state
        extra=.05*(h-1) if scale=="original" else 0.
        if fields is None and weight==10.:
            values,_=planned_scores(prior,self.prev,self.cmd,np.full(len(self.cmd),h),h,remaining,ending=="tail",self.goal,
                        self.intercept,self.steady,ending=="steady",extra,p.bound,p.r,p.c,p.inverse,p.forcing,p.feedback)
        else:
            pred=reference(prior,self.cmd,h,p.r,p.c,p.inverse,p.forcing) if fields is None else grid(fields[:,:h],256)
            values,_=rate_paths(pred,self.cmd,self.prev,self.goal,p.bound,weight,extra)
            if ending=="tail":
                values+=continuation(np.ascontiguousarray(pred[:,-1]),self.cmd,remaining-h,self.goal,self.intercept,p.feedback,p.bound,p.r,p.c,p.inverse,p.forcing)
            elif ending=="steady":
                values+=.01*h*(np.sum((self.cmd-self.steady)**2,axis=1)-np.sum(self.cmd**2,axis=1))
        idx=int(np.argmin(values))
        return self.cmd[idx],idx


@torch.inference_mode()
def evaluate(e,rows,cell,model,variance,tuning,batch=8):
    kind=cell["kind"];k=int(cell.get("K",10));H=int(cell.get("H",8));pen=float(cell.get("penalty",10))
    if kind in ("P","B4") and H!=8:
        raise ValueError("Learned forecasts use the trained eight-step horizon")
    x=torch.arange(1,257,dtype=torch.float32)/257;space,tau=e._grid("heat",torch.device("cpu"))
    chunks=[]
    for j in range(0,len(rows),batch):
        env=[HeatScenario(e,row,variance,kind=="filter") for row in rows[j:j+batch]];n=len(env)
        if kind=="zero":
            for v in env:
                v.prev=np.zeros(2)
        sums=np.zeros((n,4));actions=np.zeros((n,200,2));index=np.full((n,200),-1,np.int16)
        upper=np.full(n,np.inf);lower=np.full(n,np.inf);duration=np.zeros(n,int)
        for t in range(200):
            h=min(H,200-t)
            obs=[v.observe(e,t,kind,k,tuning) for v in env];learned=fields=None
            if kind in ("P","B4","learned"):
                o={key:torch.as_tensor(np.stack([v[key] for v in obs])) for key in e.OBS_KEYS}
                if kind=="learned":
                    learned=model.predict_initial(o,x).numpy().astype(float)
                else:
                    cmd=torch.as_tensor(np.stack([v.cmd for v in env]),dtype=torch.float32)
                    fields=model(o,cmd,space,tau).numpy().astype(float)
            for i,v in enumerate(env):
                state=v.estimated(t) if kind=="filter" else learned[i] if learned is not None else None
                u,idx=v.choose(h,200-t,kind,cell["scale"],cell["ending"],pen,fields[i] if fields is not None else None,state)
                q=v.p.scipy_step(v.q,u);sums[i]+=cost_components(q,u,v.prev,v.goal,v.p.bound)
                up=v.p.bound-float(q.max());lo=float(q.min());upper[i]=min(up,upper[i]);lower[i]=min(lo,lower[i])
                duration[i]+=min(up,lo)<-1.e-7
                actions[i,t]=u;index[i,t]=idx;v.stream.actions.append(u.copy());v.q=q;v.prev=u
        chunks.append(dict(parent_id=np.array([v.pid for v in env]),components=sums,episode_cost=sums.sum(1),
                           actions=actions,selected_index=index,upper_distance=upper,lower_distance=lower,event_ticks=duration))
    return {k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}


def population_rows(data,bound):
    rows=[]
    for i,pid in enumerate(data["parent_id"]):
        rows.append(dict(id=str(pid),initial=data["initial"][i],kappa=float(data["kappa"][i]),decay=float(data["decay"][i]),bound=bound,
            goals=[data["goal"][i].astype(float),data["goal_step_field"][i].astype(float)],switch=int(data["goal_step_tick"][i]),
            stress=str(data["role"][i])=="locked_delay_dropout"))
    return rows
