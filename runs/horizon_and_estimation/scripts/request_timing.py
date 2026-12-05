"""Fresh complete-request timing for fitted-seed variation and exact candidate deduplication."""
import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from heldout_observer import device_status,save_json,sha


def unique_indices(commands):
    # Keep the first original index, including tie behavior.
    view=np.ascontiguousarray(commands.astype(np.float32))
    _,first=np.unique(view,axis=0,return_index=True)
    return np.sort(first)


def cells(archive,seed):
    freeze=json.loads((archive/"evidence/heldout_policy.json").read_text())
    roster=[]
    for system in ("burgers","heat"):
        for group in ("original","selected_new"):
            for method in ("P","B4"):
                cp=next(c for c in freeze[group+"_models"][system+"_"+method] if c["seed"]==seed)
                for label,design in (("baseline",freeze["baseline_design"]),("selected",freeze["selected_design"][system])):
                    roster.append(dict(pde=system,kind=method,label=group+"_"+method+"_"+label,seed=seed,
                        checkpoint=cp["checkpoint"],checkpoint_sha256=cp["checkpoint_sha256"],K=design["K"],mode=design["score"],dedup=False))
        if seed==23:
            for method in ("P","B4","RS-true"):
                cp=None if method=="RS-true" else next(c for c in freeze["original_models"][system+"_"+method] if c["seed"]==seed)
                for K in (10,50):
                    for dedup in (False,True):
                        roster.append(dict(pde=system,kind=method,label="unique_"+method+"_k"+str(K),seed=seed,K=K,mode="aligned",dedup=dedup,
                            checkpoint=cp["checkpoint"] if cp else None,checkpoint_sha256=cp["checkpoint_sha256"] if cp else None))
    return [c for c in roster if seed!=23 or c["label"].startswith("unique_")]


def loop(e,ss,keys,c,root,spec,smoke):
    from batch_objective import batch_score
    from tuned_linear import nominal_lqr_action
    snapshot,provenance=ss[c["pde"]];system=c["pde"];n=len(snapshot["tick"]);k=c["K"];kind=c["kind"]
    bound=1.2 if system=="burgers" else e.QMAX_HEAT
    x,tau=e._grid(system,torch.device("cuda"));model=None
    if c["checkpoint"]:
        cp=root/c["checkpoint"];assert sha(cp)==c["checkpoint_sha256"]
        model=e.load_controller(kind,system,c["seed"],cp,torch.device("cuda"))
    obs=[{**{key:snapshot[key][i] for key in keys},"goal_field":snapshot["goal"][i]} for i in range(n)]
    banks={};multipliers={}
    if kind=="RS-true" and system=="burgers":
        counts=set();nu=snapshot["material"][:,0].astype(float)
        for i in range(n):
            p=snapshot["previous"][i];a=nominal_lqr_action(obs[i],system,p,modes=7,input_weight=.1)
            cmd=e.candidates(system,p,np.asarray(a,np.float32),k);counts.add(len(unique_indices(cmd)) if c["dedup"] else k)
        for size in counts:
            banks[size]=e.BurgersHorizonCUDA(np.array([nu[0]]),size)
        # A graph depends on cardinality. Its scalar-viscosity propagator is selected for each parent before replay.
        wave=2*np.pi*np.fft.fftfreq(256,d=1/256)
        for v in np.unique(nu):
            multipliers[v]=torch.as_tensor(np.exp(-v*wave**2*2.5e-4/2)[None,None,:],device="cuda",dtype=torch.float64)
    def request(i):
        previous=snapshot["previous"][i];ncmd=nominal_lqr_action(obs[i],system,previous,modes=7,input_weight=.1)
        raw=e.candidates(system,previous,np.asarray(ncmd,np.float32),k)
        cmd=raw[unique_indices(raw)] if c["dedup"] else raw
        if kind=="RS-true":
            bank=banks.get(len(cmd))
            if bank is not None:
                bank.mul.copy_(multipliers[float(snapshot["material"][i,0])])
            f=e.fixed_forecasts(snapshot["state"][i:i+1],cmd[None],system,snapshot["material"][i:i+1],8,bank)
        else:
            f=model(e.observation_batch([obs[i]]),torch.as_tensor(cmd[None],device="cuda"),x,tau).cpu().numpy()
        goal=np.zeros((1,128),np.float32) if system=="burgers" else e.restrict_field(snapshot["goal"][i],system)[None]
        costs=batch_score(f,goal,cmd[None],previous[None],bound,system,c["mode"])
        u=e.project_box_slew(cmd[costs[0].argmin()],previous,-1 if system=="burgers" else 0,1,.15 if system=="burgers" else .10)
        if not np.isfinite(u).all():raise ValueError("Nonfinite request")
        return u,len(cmd)
    for i in range(n+(4 if smoke else spec["warmup_extra"])):
        request(i%n)
    start=time.perf_counter()
    count=12 if smoke else spec["requests"];lat=np.empty(count,np.int64);actions=np.empty((count,2),np.float32);counts=np.empty(count,np.int16)
    torch.cuda.synchronize()
    _,active=device_status()
    if len(active)!=1:raise RuntimeError("Timing requires exclusive device use")
    for j in range(count):
        i=j%n;before=time.perf_counter_ns();actions[j],counts[j]=request(i);lat[j]=time.perf_counter_ns()-before
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    _,after=device_status()
    if after!=active:raise RuntimeError("GPU occupancy changed during the timing window")
    raw=dict(latency_ns=lat,action_output=actions,unique_evaluated=counts,replay_parent=snapshot["parent_id"][np.arange(count)%n],
             replay_tick=snapshot["tick"][np.arange(count)%n])
    return raw,dict(p50_ms=float(np.quantile(lat,.5)/1e6),p99_ms=float(np.quantile(lat,.99)/1e6),requests=count,
                    timed_seconds=elapsed,mean_candidates=float(counts.mean()),replay=provenance)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("--seed",type=int,choices=(11,23,37),required=True);ap.add_argument("--session",type=int,choices=(1,2,3),required=True);ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args();arch=a.archive.resolve();root=arch.parents[1];sys.path.insert(0,str(arch/"scripts"))
    dev,active=device_status()
    if active:raise RuntimeError("Fresh-process timing requires exclusive H200 access")
    import evaluation_v2 as e
    from common_snapshots import OBS_KEYS
    from fixed_request_snapshots import build
    specpath=arch/"config/request_latency.json";spec=json.loads(specpath.read_text());recorder=Path(__file__)
    folder=a.run/"results"/("request_timing_smoke" if a.smoke else "request_timing")/f"seed{a.seed}_session{a.session}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"summary.json").exists():
        rec=json.loads((folder/"summary.json").read_text());assert rec["source_sha256"]==sha(recorder)
        for row in rec["rows"]:assert sha(folder/(row["id"]+".npz"))==row["sha256"]
        return
    bysys={p:build(p,2 if a.smoke else 64,(0,50,100,150)) for p in ("burgers","heat")}
    ordered=cells(arch,a.seed);perm=np.random.default_rng(spec["order_seed"]+a.session).permutation(len(ordered))
    ordered=[ordered[i] for i in perm];rows=[];initial=time.perf_counter()
    if a.smoke:ordered=[c for c in ordered if c["pde"]=="burgers" and c["K"]==10 and c["kind"]=="P"]
    proc=str(os.getpid())
    with torch.inference_mode():
        for cell in ordered:
            name=cell["pde"]+"_"+cell["label"]+("_dedup" if cell["dedup"] else "_full")
            start=time.perf_counter();raw,metrics=loop(e,bysys,OBS_KEYS,cell,root,spec,a.smoke)
            path=folder/(name+".npz");tmp=path.with_suffix(".partial.npz");np.savez_compressed(tmp,**raw);os.replace(tmp,path)
            item=dict(id=name,cell=cell,sha256=sha(path),seconds=time.perf_counter()-start,**metrics);rows.append(item)
            print(name,round(metrics["p50_ms"],3),round(metrics["p99_ms"],3),flush=True)
            gc.collect();torch.cuda.empty_cache()
    pairs=[]
    for item in rows:
        if not item["cell"]["dedup"]:continue
        other=next(x for x in rows if x["id"]==item["id"][:-5]+"full")
        with np.load(folder/(item["id"]+".npz"),allow_pickle=False) as z, np.load(folder/(other["id"]+".npz"),allow_pickle=False) as orig:
            assert np.array_equal(z["replay_parent"],orig["replay_parent"])
            differing=int(np.sum(np.any(z["action_output"]!=orig["action_output"],axis=1)))
        pairs.append(dict(condition=item["id"],fraction_p50_reduction=1-item["p50_ms"]/other["p50_ms"],
                          fraction_p99_reduction=1-item["p99_ms"]/other["p99_ms"],different_request_outputs=differing))
    save_json(folder/"summary.json",dict(rows=rows,comparisons=pairs,seed=a.seed,session=a.session,fresh_process_pid=proc,smoke=a.smoke,
          hardware=dev[2],python=platform.python_version(),torch=str(torch.__version__),seconds=time.perf_counter()-initial,
          source_sha256=sha(recorder),original_protocol_sha256=sha(specpath)))


if __name__=="__main__":
    main()
