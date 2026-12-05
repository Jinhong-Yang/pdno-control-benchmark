"""Fixed-action replay and common-snapshot grid refinement at two low viscosities."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample
from threadpoolctl import threadpool_limits

from burgers_continuation import Stream,as_gpu,field_components,step
from heldout_observer import device_status,save_json,sha


VISCOSITIES=(.005,.008)
PLANTS=(256,512,1024)
SCORES=(128,256,512)
TICKS=(0,50,100,150)
SEEDS=(11,23,37)


def selection(ids,archived_nu):
    # Select by a design covariate before accessing any episode outcomes.
    selected=[];assigned=[]
    for nu in VISCOSITIES:
        order=np.lexsort((ids.astype(str),abs(archived_nu-nu)))
        eligible=[int(i) for i in order if int(i) not in selected]
        selected.extend(eligible[:8]);assigned.extend([nu]*8)
    if len(set(selected))!=16:
        raise ValueError("The shift sample must contain 16 distinct parents")
    return np.array(selected),np.array(assigned)


def spatial_grid(field,n):
    m=field.shape[-1]
    if m==n:
        return field
    if m%n==0:
        return field[...,::m//n]
    return resample(field,n,axis=-1)


def values(paths,actions,prev,original):
    h=paths.shape[-2]
    tracking=(paths**2).mean((-1,-2))
    violation=10*(np.maximum(abs(paths)-1.2,0)**2).mean((-1,-2))
    return tracking+violation+.01*(actions**2).sum(-1)+(.05 if original else .05/h)*((actions-prev[:,None])**2).sum(-1)


def layout(nu):
    return np.stack([np.array([v,-1,1,.15,.02,.16,1.2,128],np.float32) for v in nu])


def forecast(bank,q,actions,h):
    bank.q.copy_(as_gpu(q)[:,None,:]);commands=as_gpu(actions)
    return np.stack([step(bank,commands).cpu().numpy().copy() for _ in range(h)],axis=2)


@torch.inference_mode()
def rollout(e,ids,initial,nu,seeds,method,mode,P=None):
    batch=len(ids);plant=e.BurgersHorizonCUDA(nu,1)
    solver=e.BurgersHorizonCUDA(nu,10) if method=="RS" else None
    stream=Stream(e,ids,["locked_coefficient_ood"]*batch,layout(nu))
    pulse=np.stack([v if (v:=e.truth_pulse(int(x))) is not None else np.zeros(256) for x in seeds])
    q=initial.astype(float);prev=np.zeros((batch,2));history=[];states=[];cost=np.zeros(batch)
    xs,ts=e._grid("burgers",torch.device("cuda"))
    for t in range(200):
        obs,nom=stream.observe(q,t,prev);h=min(8,200-t)
        commands=np.stack([e.candidates("burgers",p.astype(np.float32),n.astype(np.float32),10) for p,n in zip(prev,nom)])
        if method=="B0":
            u=nom
        else:
            if method=="RS":
                path=spatial_grid(forecast(solver,q,commands,h),128)
            else:
                path=P(e.observation_batch(obs),torch.as_tensor(commands,device="cuda"),xs,ts).cpu().numpy()[:,:,:h]
            score=values(path,commands,prev,mode=="original")
            u=commands[np.arange(batch),score.argmin(1)]
        if method=="B0":
            states.append(q.copy())
        plant.q.copy_(as_gpu(q)[:,None,:])
        qnew=step(plant,as_gpu(u)[:,None,:],as_gpu(pulse)[:,None,:] if t==100 else None)[:,0].cpu().numpy().copy()
        cost+=field_components(as_gpu(qnew),as_gpu(u),as_gpu(prev)).sum(-1).cpu().numpy()
        for i in range(batch):
            stream.actions[i].append(u[i].copy())
        history.append(u.copy());prev=u;q=qnew
    return np.stack(history,axis=1),cost,np.stack(states,axis=1) if states else None


def snapshots(e,ids,nu,q,actions,k):
    b=len(ids);stream=Stream(e,ids,["locked_coefficient_ood"]*b,layout(nu))
    states=[];commands=[];prevs=[];observations=[];parents=[];ticks=[]
    for t in range(max(TICKS)+1):
        previous=actions[:,t-1] if t else np.zeros((b,2))
        obs,nom=stream.observe(q[:,t],t,previous)
        if t in TICKS:
            states.extend(q[:,t]);observations.extend(obs);prevs.extend(previous)
            commands.extend(e.candidates("burgers",p.astype(np.float32),n.astype(np.float32),k) for p,n in zip(previous,nom))
            parents.extend(ids);ticks.extend([t]*b)
        for i in range(b):
            stream.actions[i].append(actions[i,t].copy())
    return np.stack(states),np.stack(commands),np.stack(prevs),observations,np.array(parents),np.array(ticks)


@torch.inference_mode()
def replay(e,initial,nu,seeds,actions,n):
    # Replay all policies together under exactly the same actions on each physical grid.
    a=np.stack(actions);npol,b=a.shape[:2];nuc=np.tile(nu,npol)
    solver=e.BurgersHorizonCUDA(nuc,1,n)
    q=spatial_grid(np.tile(initial,(npol,1)).astype(float),n);solver.q.copy_(as_gpu(q)[:,None,:])
    pulse=as_gpu(np.stack([v if (v:=e.truth_pulse(int(s),n)) is not None else np.zeros(n) for s in np.tile(seeds,npol)]))[:,None,:]
    totals=np.zeros((npol*b,4));prev=as_gpu(np.zeros((npol*b,2)))
    for t in range(200):
        u=as_gpu(a[:,:,t].reshape(-1,2))
        field=step(solver,u[:,None,:],pulse if t==100 else None)[:,0]
        totals+=field_components(field,u,prev).cpu().numpy()
        prev=u
    return totals.reshape(npol,b,4)


def compare_ranking(fine,coarse,cmd):
    good=[];same=[];margins=[]
    for rf,v,a in zip(fine,coarse,cmd):
        _,ind=np.unique(a,axis=0,return_index=True);ind=np.sort(ind)
        order=np.argsort(rf[ind],kind="stable");first=rf[ind[order[0]]]
        gap=rf[ind[order[1]]]-first
        margins.append(gap);good.append(gap>=1.e-6*abs(first))
        same.append(ind[order[0]]==ind[np.argmin(v[ind])])
    good=np.array(good);same=np.array(same)
    return {"non_near_ties":int(good.sum()),"agreements":int(same[good].sum()),
            "agreement":float(same[good].mean()) if np.any(good) else None,"all_agreement":float(same.mean())}


@torch.inference_mode()
def run(e,d,nu,models,target,spec):
    ids=d["parent_id"];initial=d["initial"];seeds=d["disturbance_seed"];paths={};costs={};stats={}
    arms=[("B0","aligned",None)]+[("RS",m,None) for m in ("original","aligned")]
    arms += [("P",m,s) for m in ("original","aligned") for s in SEEDS]
    hist={}
    for method,mode,s in arms:
        key=method+"_"+mode+("_"+str(s) if s else "")
        out=target/("closed_"+key+".npz")
        if not out.exists():
            action,cost,states=rollout(e,ids,initial,nu,seeds,method,mode,models.get(s))
            record={"action":action,"cost":cost}
            if states is not None:
                record["states"]=states
            save_arrays(out,record,spec)
        with np.load(out,allow_pickle=False) as z:
            assert str(z["design_sha256"])==spec
            hist[key]=z["action"];costs[key]=z["cost"]
            if method=="B0":
                b0=z["states"]
    for n in PLANTS:
        out=target/f"fixed_actions_plant{n}.npz"
        if not out.exists():
            comp=replay(e,initial,nu,seeds,list(hist.values()),n)
            save_arrays(out,dict(components=comp,arm=np.array(list(hist)),parent_id=ids),spec)
        with np.load(out,allow_pickle=False) as z:
            assert str(z["design_sha256"])==spec and list(z["arm"])==list(hist)
            vals=z["components"].sum(-1);paths[n]=dict(zip(hist,vals))
            if n==256 and max(np.max(np.abs(paths[n][k]-costs[k])) for k in hist)>1.e-8:
                raise ValueError("Same-grid replay disagrees with the generated control trajectory")
    stats["excess_cost_by_grid"]={}
    for n,rows in paths.items():
        denom=rows["B0_aligned"]
        dist={}
        for method in ("RS","P"):
            for mode in ("original","aligned"):
                chosen=np.mean([v for k,v in rows.items() if k.startswith(method+"_"+mode)],axis=0)
                result={}
                for nlabel,sel in [("both",np.ones(len(nu),bool))]+[(str(x),nu==x) for x in VISCOSITIES]:
                    result[nlabel]=float(100*(chosen[sel]-denom[sel]).mean()/denom[sel].mean())
                dist[method+"_"+mode]=result
        stats["excess_cost_by_grid"][n]=dist
    stats["max_absolute_cost_change_pp"]=max(abs(stats["excess_cost_by_grid"][n][k][s]-v)
          for k,row in stats["excess_cost_by_grid"][1024].items() for s,v in row.items() for n in PLANTS)
    rank=[]
    for k in (10,50):
        q,cmd,prev,obs,pids,ticks=snapshots(e,ids,nu,b0,hist["B0_aligned"],k)
        nu_for=np.tile(nu,len(TICKS));out=target/f"snapshot_ranking_k{k}.npz";fields={}
        if not out.exists():
            for n in PLANTS:
                # Small batches bound the graph workspace for K=50 at 1024 points.
                off={m:[] for m in SCORES}
                for lo in range(0,len(q),8):
                    sl=slice(lo,lo+8);bank=e.BurgersHorizonCUDA(nu_for[sl],k,n)
                    full=forecast(bank,spatial_grid(q[sl],n),cmd[sl],8)
                    for m in SCORES:
                        projected=spatial_grid(full,m)
                        off[m].append(np.stack([values(projected,cmd[sl],prev[sl],flag) for flag in (True,False)]))
                    del bank
                for m in SCORES:
                    fields[f"RS_t{n}_s{m}"]=np.concatenate(off[m],axis=1)
            _,tau=e._grid("burgers",torch.device("cuda"))
            for seed,model in models.items():
                for m in SCORES:
                    x=torch.arange(m,dtype=torch.float32,device="cuda")/m
                    outscore=[]
                    for lo in range(0,len(q),8):
                        sl=slice(lo,lo+8)
                        pred=model(e.observation_batch(obs[sl]),torch.as_tensor(cmd[sl],device="cuda"),x,tau).cpu().numpy()
                        outscore.append(np.stack([values(pred,cmd[sl],prev[sl],flag) for flag in (True,False)]))
                    fields[f"P{seed}_s{m}"]=np.concatenate(outscore,axis=1)
            save_arrays(out,dict(parent_id=pids,tick=ticks,commands=cmd,**fields),spec)
        with np.load(out,allow_pickle=False) as z:
            assert str(z["design_sha256"])==spec
            for n in PLANTS:
                for m in SCORES:
                    for mode,label in enumerate(("original","aligned")):
                        for method in ["RS"]+["P"+str(s) for s in SEEDS]:
                            fine=z["RS_t1024_s512" if method=="RS" else method+"_s512"][mode]
                            coarse=z[f"RS_t{n}_s{m}" if method=="RS" else f"{method}_s{m}"][mode]
                            for label_nu,sel in [("both",np.ones(len(pids),bool))]+[(str(x),nu_for==x) for x in VISCOSITIES]:
                                rank.append(dict(k=k,predictor=method,plant=n,score_grid=m,score=label,viscosity=label_nu,
                                    **compare_ranking(fine[sel],coarse[sel],cmd[sel])))
    stats["rankings"]=rank
    stats["min_pooled_non_tie_agreement"]=min(x["agreement"] for x in rank if x["viscosity"]=="both" and x["agreement"] is not None)
    stats["both_tolerances_met"]=stats["max_absolute_cost_change_pp"]<=.25 and stats["min_pooled_non_tie_agreement"]>=.95
    return stats


def save_arrays(path,data,design_hash):
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,design_sha256=np.array(design_hash),**data)
    os.replace(tmp,path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("population",type=Path)
    p.add_argument("output",type=Path);a=p.parse_args();archive=a.archive.resolve();root=archive.parents[1]
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    dev,active=device_status()
    if active:
        raise RuntimeError("Another compute process occupies the requested H200")
    target=a.output;target.mkdir(exist_ok=True,parents=True);started=time.perf_counter()
    jobs=json.loads((archive/"config/control_protocol.json").read_text())["jobs"]
    ck={s:root/next(j["checkpoint"] for j in jobs if j["pde"]=="burgers" and j["predictor"]=="P" and j.get("seed")==s) for s in SEEDS}
    with np.load(a.population,allow_pickle=False) as z:
        i,nu=selection(z["parent_id"],z["nu"]);d={k:z[k][i] for k in ("parent_id","disturbance_seed")}
        d["initial"]=z["state_true"][i,0];source_nu=z["nu"][i]
        archived_source=str(z["archived_source_sha256"]) if "archived_source_sha256" in z else sha(a.population)
    receipt={"selection":"Eight nearest distinct coefficient-shift parents per target, tie-broken by parent ID before reading outcomes. Replace the source viscosity with the specified value.",
        "ids":d["parent_id"].tolist(),"source_nu":source_nu.tolist(),"assigned_nu":nu.tolist(),"population_sha256":sha(a.population),
        "original_shift_population_sha256":archived_source,
        "sources":{p.name:sha(p) for p in (Path(__file__),Path(e.__file__),Path(e.legacy.__file__),Path(__file__).with_name("burgers_continuation.py"),Path(sys.modules[e.BurgersHorizonCUDA.__module__].__file__))},
        "model_sha256":{s:sha(p) for s,p in ck.items()},"snapshots":list(TICKS),
        "P_grid":"Evaluate the same continuous trunk at each scoring grid on the common 256-grid B0 observations.",
        "reference_grid":"Spatial decimation on nested lower grids; periodic Fourier prolongation for 256-to-512 scoring.",
        "same_grid_cost":"Compare fixed action sequences from the clipped H8 256/128 controllers against original B0 within each replay grid."}
    design=hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()
    f=target/"design.json"
    if f.exists():
        assert json.loads(f.read_text())["design_sha256"]==design
    else:
        save_json(f,dict(receipt,design_sha256=design))
    with threadpool_limits(limits=1):
        models={s:e.load_controller("P","burgers",s,c,torch.device("cuda")) for s,c in ck.items()}
        results=run(e,d,nu,models,target,design)
    save_json(target/"summary.json",dict(results,seconds=time.perf_counter()-started,design_sha256=design,device=dev[2],
        results_sha256={f.name:sha(f) for f in sorted(target.glob("*.npz"))}))
    print("Low-viscosity refinement",results["max_absolute_cost_change_pp"],results["min_pooled_non_tie_agreement"],flush=True)


if __name__=="__main__":
    main()
