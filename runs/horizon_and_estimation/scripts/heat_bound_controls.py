"""Controller clearances and offline cost gaps on all screened reachable-bound configurations."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from heldout_observer import load_observer,save_json,sha
from heat_control_policy import evaluate


def worker(job):
    archive,run,ratio,kind,seed,weight=job
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    primary=run/"results/attainable_bounds";target=run/"results/attainable_bounds_controls";source=json.loads((primary/"summary.json").read_text())
    design=source["design_sha256"];assert sha(primary/"design_freeze.json")==design
    cfg=next(x for x in source["configurations"] if x["ratio"]==ratio);assert not cfg["active"]
    rows=[];offline=[];original={}
    for name,dig in sorted(cfg["result_sha256"].items()):
        f=primary/name;assert sha(f)==dig
        with np.load(f,allow_pickle=False) as z:
            assert str(z["design_sha256"])==design
            rows.append(dict(id=str(z["id"]),kappa=float(z["kappa"]),decay=float(z["decay"]),initial=z["initial"],goals=z["goals"],
                        bound=float(z["upper_bound"]),switch=100,stress=True))
            offline.append(float(z["valid_cost_lower_bound"]))
            for k in ("B0","reference_no_penalty","reference_with_penalty"):
                original.setdefault(k,[]).append(float(z[k+"_cost"]))
    root=archive.parents[1];jobs=json.loads((archive/"config/control_protocol.json").read_text())["jobs"]
    if kind=="learned":
        cp=root/next(j["checkpoint"] for j in jobs if j["id"]=="RSobs_NH_K10_aligned")
    elif kind in ("P","B4"):
        cp=root/next(j["checkpoint"] for j in jobs if j["pde"]=="heat" and j["predictor"]==kind and j.get("seed")==seed)
    else:
        cp=None
    cell=dict(kind=kind,H=8,K=10,scale="normalized",ending="none",penalty=weight)
    ident=dict(cell=cell,seed=seed,ratio=ratio,design_sha256=design,primary_summary_sha256=sha(primary/"summary.json"),
        script_sha256={x.name:sha(x) for x in (Path(__file__),Path(__file__).with_name("heat_control_policy.py"),
                 Path(__file__).with_name("heat_error_dose.py"),Path(__file__).with_name("heat_short_forecasts.py"))},
        checkpoint_sha256=sha(cp) if cp else None)
    label=f"ratio{round(100*ratio):02d}_{kind}_w{weight}_s{seed}";out=target/(label+".npz");meta=out.with_suffix(".json")
    if meta.exists():
        rec=json.loads(meta.read_text());assert rec["identity"]==ident and rec["result_sha256"]==sha(out)
        return label
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        if kind=="learned":
            model=load_observer(e,cp,"heat","cpu")
        elif kind in ("P","B4"):
            model=e.load_controller(kind,"heat",seed,cp,torch.device("cpu"))
        else:
            model=None
        result=evaluate(e,rows,cell,model,None,None)
    if kind=="B0" and np.max(abs(result["episode_cost"]-original["B0"]))>1.e-8:
        raise ValueError("Causal B0 replay differs from the screening run")
    result["gap_above_certified_lower_bound"]=result["episode_cost"]-np.array(offline)
    assert result["gap_above_certified_lower_bound"].min()>-1.e-5
    tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**result);os.replace(tmp,out)
    save_json(meta,dict(identity=ident,result_sha256=sha(out),seconds=time.perf_counter()-start))
    return label


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("--workers",type=int,default=3);a=ap.parse_args();folder=a.run/"results/attainable_bounds_controls";folder.mkdir(parents=True,exist_ok=True)
    cells=[("B0",0,10),("learned",0,0),("learned",0,10)]+[(model,s,10) for model in ("P","B4") for s in (11,23,37)]
    jobs=[(a.archive.resolve(),a.run.resolve(),ratio,model,s,w) for ratio in (.4,.65,.9) for model,s,w in cells]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name in ex.map(worker,jobs):
            print(name,flush=True)
    result=[]
    for ratio in (.4,.65,.9):
        for kind in ("B0","learned","P","B4"):
            for weight in ((0,10) if kind=="learned" else (10,)):
                by=[]
                for seed in ((11,23,37) if kind in ("P","B4") else (0,)):
                    f=folder/f"ratio{round(100*ratio):02d}_{kind}_w{weight}_s{seed}.npz"
                    with np.load(f,allow_pickle=False) as z:
                        by.append([z["upper_distance"],z["lower_distance"],z["event_ticks"]>0,z["gap_above_certified_lower_bound"],z["episode_cost"]])
                values=np.stack(by).mean(0)
                result.append(dict(ratio=ratio,kind=kind,penalty=weight,n=32,
                    upper_distance_quantiles_0_25_50_75_100=np.quantile(values[0],[0,.25,.5,.75,1]).tolist(),
                    lower_distance_quantiles_0_25_50_75_100=np.quantile(values[1],[0,.25,.5,.75,1]).tolist(),
                    mean_scenario_fit_event_fraction=float(values[2].mean()),parents_with_any_fit_event=int((values[2]>0).sum()),
                    mean_cost_gap_above_lower_bound=float(values[3].mean()),episode_cost_mean=float(values[4].mean())))
    save_json(folder/"summary.json",{"configurations":result,"seed_handling":"Average within each scenario, also report the union of events across its fitted models.",
                     "reference_controls":"Three screening-controller arms and offline certificates are recorded in attainable_bounds/summary.json."})


if __name__=="__main__":
    main()
