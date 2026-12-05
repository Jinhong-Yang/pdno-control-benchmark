"""Compare frozen original, validation-selected and newly fitted models on matched development controls."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from heldout_observer import device_status,save_json,sha


def candidates(archive,run,pde,group):
    root=archive.parents[1];freeze=json.loads((archive/"evidence/heldout_policy.json").read_text())
    rows=[]
    for method in ("P","B4"):
        for entry in freeze["original_models"][pde+"_"+method]:
            rows.append(("original",method,entry["seed"],root/entry["checkpoint"],entry["checkpoint_sha256"]))
        if method=="P":
            for entry in freeze["selected_new_models"][pde+"_P"]:
                rows.append(("adaptive",method,entry["seed"],root/entry["checkpoint"],entry["checkpoint_sha256"]))
    if group in ("all","physics"):
        for seed in (11,23,37):
            f=archive/f"checkpoints/physics_weights/{pde}_data_s{seed}.pt";rows.append(("data_only","P",seed,f,sha(f)))
    for f in sorted((run/"results/fits").glob("*/receipt.json")):
        m=json.loads(f.read_text());c=m["cell"]
        if c["pde"]!=pde:
            continue
        cp=f.parent/"model.pt"
        assert m["checkpoint_sha256"]==sha(cp) and not m["smoke"]
        label="normalized_fit" if c["arm"]=="normalized" else c["arm"]+str(c["target"]).replace(".","p")
        rows.append((label,c["method"],c["seed"],cp,m["checkpoint_sha256"]))
    if group=="normalized":
        rows=[v for v in rows if v[0] in ("original","adaptive","normalized_fit")]
    if group=="physics":
        rows=[v for v in rows if v[0]=="data_only" or v[0].startswith(("residual","balance"))]
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("system",choices=("burgers","heat"));ap.add_argument("--group",choices=("all","normalized","physics"),default="all")
    ap.add_argument("--only",choices=("original","adaptive","normalized_fit","data_only"));ap.add_argument("--batch",type=int)
    a=ap.parse_args();arch=a.archive.resolve();run=a.run.resolve();pde=a.system;root=arch.parents[1]
    sys.path.insert(0,str(arch/"scripts"));import evaluation_v2 as e
    if pde=="burgers":
        from burgers_model_policy import model_episodes
        dev,active=device_status()
        if active:
            raise RuntimeError("Requested H200 already has another compute process")
        support=[Path(__file__).with_name(n) for n in ("burgers_model_policy.py","burgers_continuation.py","low_viscosity_resolution.py")]
        device=torch.device("cuda");device_name=dev[2];batch=a.batch or 32
    else:
        from heat_control_policy import evaluate,population_rows
        from run_heat import load_inputs
        support=[Path(__file__).with_name(n) for n in ("heat_control_policy.py","heat_error_dose.py","heat_short_forecasts.py","heat_rollout.py","run_heat.py")]
        device=torch.device("cpu");device_name="CPU";batch=a.batch or 8
    sources={f.name:sha(f) for f in [Path(__file__),Path(e.__file__),Path(e.legacy.__file__),*support]}
    base=e.legacy.source_for(pde)
    if pde=="heat":
        pop=population_rows(load_inputs(base,128),e.QMAX_HEAT)
    else:
        with np.load(base,allow_pickle=False) as z:
            pop={k:z[k] for k in ("parent_id","nu","role","disturbance_seed")};pop["state_true"]=z["state_true"][:,:1]
        ix=np.argsort(pop["parent_id"].astype(str),kind="stable")[:128]
    roster=candidates(arch,run,pde,a.group);roster=[item for item in roster if not a.only or a.only==item[0]]
    outdir=run/"results/fitted_development"/pde;outdir.mkdir(parents=True,exist_ok=True);pop_sha=sha(base)
    with threadpool_limits(limits=1):
        for family,method,seed,cp,expected in roster:
            assert sha(cp)==expected
            model=None
            for K in (10,50):
                label=f"{family}_{method}_s{seed}_k{K}";out=outdir/(label+".npz");meta=out.with_suffix(".json")
                cell=dict(kind=method,K=K,H=8,scale="normalized",ending="none",penalty=10)
                ident=dict(family=family,seed=seed,cell=cell,code_sha256=sources,checkpoint_sha256=expected,population_sha256=pop_sha,n=128,batch=batch)
                if meta.exists():
                    old=json.loads(meta.read_text());assert old["identity"]==ident and old["result_sha256"]==sha(out)
                    continue
                if model is None:
                    model=e.load_controller(method,pde,seed,cp,device)
                start=time.perf_counter()
                if pde=="heat":
                    rows=evaluate(e,pop,cell,model,None,None,batch)
                else:
                    rows=model_episodes(e,pop,ix,model,cell,batch)
                assert len(set(rows["parent_id"].astype(str)))==128 and np.isfinite(rows["episode_cost"]).all()
                tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**rows);os.replace(tmp,out)
                save_json(meta,{"identity":ident,"result_sha256":sha(out),"device":device_name,"seconds":time.perf_counter()-start})
                print(pde,label,"mean",rows["episode_cost"].mean(),flush=True)


if __name__=="__main__":
    main()
