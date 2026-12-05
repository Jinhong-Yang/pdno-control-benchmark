"""Scenario-paired state and operator error interventions under closed-loop observations."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import interp1d
from threadpoolctl import threadpool_limits

from heat_rollout import HeatPlant,advance,cost_components,plans
from heat_short_forecasts import continuation,rate_paths,reference
from run_heat import Observations,load_inputs,sha
from heldout_observer import load_observer


SCORES=("original","normalized","continuation")
BETAS=(0.,.25,.5,.75,1.,1.5,2.)
ALPHAS=(0.,.5,1.,2.,4.)


def grid(field,n):
    m=field.shape[-1]
    if m==n:
        return field
    x=np.arange(1,n+1)*(m+1)/(n+1)
    j=np.floor(x).astype(int);weight=x-j
    ext=np.pad(field,[(0,0)]*(field.ndim-1)+[(1,1)])
    return ext[...,j]*(1-weight)+ext[...,j+1]*weight


def mix(left,right,amount):
    if amount==0:
        return left
    if amount==1:
        return right
    return left+amount*(right-left)


def scoring(p,pred,cmds,prev,goal,intercept,h,remaining,kind):
    if kind=="continuation":
        pred=grid(pred,256)
    score_goal=grid(goal,pred.shape[-1])
    q,active=rate_paths(pred,cmds,prev,score_goal,p.bound,10.,.05*(h-1) if kind=="original" else 0.)
    if kind=="continuation":
        endpoints=np.ascontiguousarray(pred[:,-1])
        q+=continuation(endpoints,cmds,remaining-h,goal,intercept,p.feedback,p.bound,p.r,p.c,p.inverse,p.forcing)
    return q,active


def metrics(v,w,cmd):
    _,ind=np.unique(cmd,axis=0,return_index=True);unique=np.sort(ind)
    tv=v[unique];wv=w[unique];order=np.argsort(tv,kind="stable");pred=int(np.argmin(wv))
    margin=tv[order[1]]-tv[order[0]] if len(order)>1 else np.inf
    span=np.ptp(wv-tv)
    same=pred==order[0]
    if margin>span+1e-12 and not same:
        raise RuntimeError("Score perturbation exceeded the decision bound")
    return unique[pred],tv[pred]-tv[order[0]],same,margin,span


class Parent:
    def __init__(self,e,data,row):
        from pdno.controllers.linear import _heat_gain
        self.pid=str(data["parent_id"][row]);k=float(data["kappa"][row]);rho=float(data["decay"][row])
        self.p=HeatPlant(k,rho,e.QMAX_HEAT,_heat_gain);self.q=data["initial"][row].astype(float);self.prev=np.full(2,.4)
        self.goals=[data["goal"][row].astype(float),data["goal_step_field"][row].astype(float)]
        self.switch=int(data["goal_step_tick"][row]);self.terms=[self.p.goal_terms(g)[0] for g in self.goals]
        self.obs=Observations(e,self.pid,np.array([k,rho,0,1,.1,.02,.16,128],np.float32),200,False)

    def observe(self,t):
        n=int(self.switch>=0 and t>=self.switch)
        self.goal,self.intercept=self.goals[n],self.terms[n]
        nom,o=self.obs.at(self.q,t,self.goal,self.prev,self.p,self.intercept,True)
        self.commands=plans(self.prev,nom,min(8,200-t),False,False,self.prev,-1)[0]
        return o

    def ref(self,state,h):
        p=self.p
        return reference(state,self.commands,h,p.r,p.c,p.inverse,p.forcing)


class Predictor:
    def __init__(self,e,observer,full):
        self.e=e;self.observer=observer;self.full=full
        self.x=torch.arange(1,257,dtype=torch.float32)/257
        self.model_grid=e._grid("heat",torch.device("cpu"))

    @torch.inference_mode()
    def reconstruct(self,obs,commands,need_p):
        o={k:torch.as_tensor(np.stack([v[k] for v in obs])) for k in self.e.OBS_KEYS}
        states=self.observer.predict_initial(o,self.x).numpy().astype(float)
        output=None
        if need_p:
            cmd=torch.as_tensor(np.stack(commands),dtype=torch.float32)
            output=self.full(o,cmd,*self.model_grid).numpy().astype(float)
        return states,output


def independent(p,path,cmd,prev,goal,intercept,h,remaining,kind):
    # Independent NumPy stage reductions and SciPy-banded continuation.
    if kind=="continuation":
        if path.shape[-1]!=256:
            nodes=np.linspace(0,1,path.shape[-1]+2);x=np.arange(1,257)/257
            extended=np.pad(path,((0,0),(0,0),(1,1)))
            path=interp1d(nodes,extended,axis=-1,assume_sorted=True)(x)
    if len(goal)!=path.shape[-1]:
        goal=np.interp(np.arange(1,path.shape[-1]+1)/(path.shape[-1]+1),np.linspace(0,1,len(goal)+2),np.r_[0.,goal,0.])
    totals=np.mean((path-goal)**2,axis=-1).sum(1)+.01*h*(cmd*cmd).sum(1)
    totals+=(.05*h if kind=="original" else .05)*((cmd-prev)**2).sum(1)
    totals+=10*np.mean(np.maximum(-path,0)**2+np.maximum(path-p.bound,0)**2,axis=-1).sum(1)
    if kind=="continuation":
        for j,u0 in enumerate(cmd):
            q=path[j,-1].copy();last=u0
            for _ in range(remaining-h):
                u=np.clip(intercept-p.feedback@q,np.maximum(0.,last-.1),np.minimum(1.,last+.1))
                q=p.scipy_step(q,u);totals[j]+=cost_components(q,u,last,goal,p.bound).sum();last=u
    return totals


def endpoint_audit(e,data,pred,trace,output):
    # Use stored RS-true trajectories, reconstructing every observation up to each snapshot.
    ids=data["parent_id"].astype(str);idx={str(pid):i for i,pid in enumerate(trace["parent_id"])}
    if set(ids)!=set(idx):
        raise ValueError("Trace and population have different parents")
    observations=0;comparisons=0;maxerr=0.;changes=0;non_tie=0
    for start in range(0,len(ids),8):
        env=[Parent(e,data,i) for i in range(start,min(start+8,len(ids)))]
        for t in range(200):
            obs=[]
            for v in env:
                j=idx[v.pid];v.q=trace["state_true"][j,t].astype(float)
                v.prev=trace["action_applied"][j,t-1].astype(float) if t else np.ones(2)*.4
                obs.append(v.observe(t))
            if t in (0,50,100,150,199):
                hats,learned=pred.reconstruct(obs,[v.commands for v in env],True)
                for b,v in enumerate(env):
                    observations+=1;h=min(8,200-t)
                    direct=[v.ref(v.q,h),v.ref(hats[b],h)]
                    p0,p1=grid(direct[1],128),learned[b,:,:h]
                    items=[(mix(v.q,hats[b],i),direct[int(i)],i) for i in (0.,1.)]
                    paths=[(v.ref(state,h),expected) for state,expected,_ in items]
                    paths.extend([(mix(p0,p1,i),p0 if i==0 else p1) for i in (0.,1.)])
                    for built,exact in paths:
                        if not np.array_equal(built,exact):
                            raise ValueError("Endpoint field was interpolated")
                        for kind in SCORES:
                            calc,_=scoring(v.p,built,v.commands,v.prev,v.goal,v.intercept,h,200-t,kind)
                            base=independent(v.p,exact,v.commands,v.prev,v.goal,v.intercept,h,200-t,kind)
                            err=np.linalg.norm(calc-base)/max(np.linalg.norm(base),1e-15)
                            maxerr=max(float(err),maxerr);comparisons+=1
                            _,ret=np.unique(v.commands,axis=0,return_index=True);ret=np.sort(ret)
                            dif=np.sort(base[ret]);near=dif[1]-dif[0]<1e-6*abs(dif[0])
                            if not near:
                                non_tie+=1
                                changes+=int(ret[np.argmin(calc[ret])]!=ret[np.argmin(base[ret])])
            for v in env:
                v.obs.actions.append(trace["action_applied"][idx[v.pid],t].copy())
    result={"parents":len(ids),"stored_trajectory_snapshots":observations,"score_vectors":comparisons,"maximum_relative_score_error":maxerr,
            "non_near_ties":non_tie,"non_near_tie_index_disagreements":changes,"ticks":[0,50,100,150,199],
            "passed":maxerr<=1e-6 and changes==0}
    if not result["passed"]:
        raise ValueError(result)
    return result


def evaluate(e,data,model,branch,dose,kind):
    collected=[]
    for start in range(0,len(data["parent_id"]),8):
        env=[Parent(e,data,i) for i in range(start,min(start+8,len(data["parent_id"])))]
        B=len(env);sums=np.zeros((B,200,4));stats=np.zeros((B,200,8));actions=np.zeros((B,200,2));picks=np.zeros((B,200),np.int8)
        for t in range(200):
            obs=[v.observe(t) for v in env];h=min(8,200-t)
            hats,learned=model.reconstruct(obs,[v.commands for v in env],branch=="operator" and dose!=0)
            for b,v in enumerate(env):
                truth=v.ref(v.q,h)
                if branch=="state":
                    initial=mix(v.q,hats[b],dose)
                    prediction=truth if dose==0 else v.ref(initial,h)
                    baseline=truth
                else:
                    initial=hats[b]
                    baseline=grid(v.ref(initial,h),128)
                    prediction=baseline if dose==0 else mix(baseline,learned[b,:,:h],dose)
                    truth=grid(truth,128)
                vs,active=scoring(v.p,prediction,v.commands,v.prev,v.goal,v.intercept,h,200-t,kind)
                vr=vs if branch=="state" and dose==0 else scoring(v.p,truth,v.commands,v.prev,v.goal,v.intercept,h,200-t,kind)[0]
                pick,regret,agree,margin,span=metrics(vr,vs,v.commands)
                u=v.commands[pick]
                # Store squared energies summed over the same visited candidate/space/time set.
                stats[b,t]=[np.sum((prediction-baseline)**2),np.sum(baseline**2),regret,agree,margin,span,
                            np.mean(initial<0),np.any(active)]
                new=np.empty_like(v.q);advance(v.q,new,u,v.p.r,v.p.c,v.p.inverse,v.p.forcing)
                sums[b,t]=cost_components(new,u,v.prev,v.goal,v.p.bound)
                actions[b,t]=u;picks[b,t]=pick;v.obs.actions.append(u.copy());v.q=new;v.prev=u
        collected.append((sums.sum((1,2)),sums.sum(1),stats,actions,picks))
    return {k:np.concatenate([v[i] for v in collected]) for i,k in enumerate(("episode_cost","components","diagnostics","actions","selection"))}


def job(args):
    root,archive,run,pop,tracefile,mode,branch,dose,score,seed,n=args
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    phase=json.loads((archive/"config/control_protocol.json").read_text())["jobs"]
    op=root/next(x["checkpoint"] for x in phase if x["pde"]=="heat" and x["predictor"]=="P" and x.get("seed")==seed)
    obs=root/next(x["checkpoint"] for x in phase if x["id"]=="RSobs_NH_K10_aligned")
    target=run/"results/heat_error_dose";target.mkdir(exist_ok=True,parents=True)
    audit=target/"endpoint_audit.json";code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name("heat_short_forecasts.py"),Path(__file__).with_name("run_heat.py"),Path(__file__).with_name("heat_rollout.py")]}
    ident={"code_sha256":code,"population_sha256":sha(pop),"observer_sha256":sha(obs),"P_sha256":sha(op),"branch":branch,"dose":dose,"score":score,"seed":seed,"n":n}
    label=f"{branch}_{dose:g}_{score}_s{seed}".replace(".","p")
    out=target/(label+".npz");meta=out.with_suffix(".json")
    if mode=="evaluate":
        ar=json.loads(audit.read_text());assert ar["code_sha256"]==code and ar["passed"]
        if meta.exists():
            old=json.loads(meta.read_text());assert old["identity"]==ident and sha(out)==old["result_sha256"]
            return label,"verified"
    with threadpool_limits(limits=1):
        data=load_inputs(pop,n);observer=load_observer(e,obs,"heat","cpu")
        pmodel=e.load_controller("P","heat",seed,op,torch.device("cpu")) if mode=="audit" or branch=="operator" and dose!=0 else None
        predictor=Predictor(e,observer,pmodel)
        if mode=="audit":
            with np.load(tracefile,allow_pickle=False) as f:
                trace={k:f[k] for k in ("parent_id","state_true","action_applied")}
            validation=endpoint_audit(e,data,predictor,trace,target)
            validation.update(code_sha256=code,trace_sha256=sha(tracefile),seed=seed,observer_sha256=sha(obs),model_sha256=sha(op))
            audit.write_text(json.dumps(validation,indent=2),encoding="utf-8")
            return "endpoint",validation
        started=time.perf_counter()
        results=evaluate(e,data,predictor,branch,dose,score)
        temp=out.with_suffix(".partial.npz");np.savez_compressed(temp,parent_id=data["parent_id"],**results);os.replace(temp,out)
        meta.write_text(json.dumps({"identity":ident,"result_sha256":sha(out),"seconds":time.perf_counter()-started,
            "columns":["squared_forecast_difference","squared_reference_energy","true_score_regret","argmin_agreement","true_margin",
                       "error_span","negative_initial_grid_fraction","any_candidate_with_active_violation"],
            "grid":"State-dose forecasts use 256 points. Operator-dose fields use 128 common coordinates, prolonged with Dirichlet endpoints to 256 for continuation scoring."},indent=2),encoding="utf-8")
        return label,round(time.perf_counter()-started,1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["audit","evaluate"])
    p.add_argument("archive",type=Path);p.add_argument("run",type=Path);p.add_argument("population",type=Path);p.add_argument("trace",type=Path)
    p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    prefix=(a.archive.resolve().parents[1],a.archive.resolve(),a.run.resolve(),a.population.resolve(),a.trace.resolve(),a.mode)
    if a.mode=="audit":
        print(job((*prefix,"state",1.,"original",23,128)),flush=True);return
    cells=[("state",v,score,23) for v in BETAS for score in SCORES]
    cells += [("operator",v,score,s) for v in ALPHAS for score in SCORES for s in (11,23,37)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(job,[(*prefix,*c,128) for c in cells]):
            print(*row,flush=True)


if __name__=="__main__":
    main()
