"""Independent Burgers development cells for horizon, viscosity and finite continuation."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from burgers_continuation import episode
from heldout_observer import device_status,save_json,sha


def inputs(nu,h,n=64):
    from pdno.data.generate import _burgers_initial,_rng_for
    ids=np.array([f"pdno-burgers-factor-development:nu{nu:.3f}:h{h}:parent{i:03d}" for i in range(n)])
    seeds=[int.from_bytes(hashlib.sha256(p.encode()).digest()[:7],"big")+2 for p in ids]
    return {"parent_id":ids,"disturbance_seed":np.array(seeds),"role":np.array(["locked_nominal"]*n),
            "state_true":np.stack([_burgers_initial(_rng_for(str(p)),256) for p in ids])[:,None,:],"nu":np.full(n,nu)}


def summarize(path,draw):
    with np.load(path,allow_pickle=False) as z:
        base=z["B0_none_cost"];stat={}
        def paired(costs):
            res=100*costs;fixed=res[draw].mean(1)/base.mean();joint=res[draw].mean(1)/base[draw].mean(1)
            return {"pp":float(res.mean()/base.mean()),"ci95":np.quantile(fixed,[.025,.975]).tolist(),
                    "ci95_joint_B0":np.quantile(joint,[.025,.975]).tolist()}
        for a,b,k in [("normalized_none","original_none","normalized_minus_original"),("normalized_continuation","original_continuation","normalized_minus_original_with_tail"),
                ("normalized_continuation","normalized_none","continuation_minus_truncated"),("original_continuation","original_none","continuation_minus_truncated_original")]:
            stat[k]=paired(z[a+"_cost"]-z[b+"_cost"])
        stat["base_cost"]=float(base.mean());stat["per_arm"]={}
        for arm in ("original_none","normalized_none","normalized_continuation","original_continuation"):
            act=z[arm+"_actions"];cls=z[arm+"_action_class"]
            stat["per_arm"][arm]={"excess":paired(z[arm+"_cost"]-base),"input_bound_fraction":float(np.any(np.abs(act)>=1-1.e-7,axis=-1).mean()),
                "selected_fraction_by_class":{name:float(np.mean(cls==i)) for i,name in enumerate(("offset","hold","B0_command","feedback","remainder"))}}
        return stat


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("--batch",type=int,default=32);args=ap.parse_args();archive=args.archive.resolve()
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    from pdno.data import generate
    dev,active=device_status()
    if active:
        raise RuntimeError("The selected H200 already has another compute process")
    folder=args.run/"results/burgers_factorial";folder.mkdir(parents=True,exist_ok=True)
    chk=args.run/"results/low_viscosity/summary.json"
    sources={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name("burgers_continuation.py"),Path(e.legacy.__file__),Path(e.__file__),
             Path(sys.modules[e.BurgersHorizonCUDA.__module__].__file__),Path(generate.__file__)]}
    records=[];ids_seen=set()
    draw=np.random.default_rng(2026120353).integers(0,64,(10000,64))
    with threadpool_limits(limits=1):
        for nu in (.01,.02,.04,.005):
            if nu==.005 and not chk.exists():
                print("0.005 cells await the low-viscosity numerical readout",flush=True)
                continue
            for h in (4,8,16):
                data=inputs(nu,h);ids=data["parent_id"]
                if ids_seen.intersection(ids):
                    raise ValueError("Development parent reuse across conditions")
                ids_seen.update(ids)
                name=f"nu{nu:.3f}_h{h}".replace(".","p");out=folder/(name+".npz");meta=out.with_suffix(".json")
                identity={"nu":nu,"horizon":h,"n":64,"batch":args.batch,"source_sha256":sources,
                          "low_viscosity_readout_sha256":sha(chk) if nu==.005 else None,"role":"dedicated development"}
                if meta.exists():
                    rec=json.loads(meta.read_text());assert rec["identity"]==identity and rec["sha256"]==sha(out)
                else:
                    started=time.perf_counter();save={"parent_id":ids,"initial":data["state_true"][:,0],
                        "disturbance_seed":data["disturbance_seed"],"nu":data["nu"]}
                    for pred,scale,remedy in [("B0","realized","none")]+[("RS-true",s,m) for m in ("none","continuation") for s in ("original","normalized")]:
                        outputs=[episode(e,data,np.arange(j,min(j+args.batch,64)),None,(pred,scale,remedy,h),None,None,200,200) for j in range(0,64,args.batch)]
                        key=("B0" if pred=="B0" else scale)+"_"+remedy
                        for field in ("cost","components","actions","action_class","initial_openloop_relative_error"):
                            save[key+"_"+field]=np.concatenate([o[field] for o in outputs])
                    tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**save);os.replace(tmp,out)
                    rec={"identity":identity,"sha256":sha(out),"seconds":time.perf_counter()-started,"device":dev[2]}
                    save_json(meta,rec)
                row=summarize(out,draw);row.update(nu=nu,horizon=h,r=h*.02*nu*(2*np.pi)**2,sha256=rec["sha256"])
                records.append(row);print("Burgers factorial",name,row["normalized_minus_original"],flush=True)
    if len(records)==12:
        passed=sum(r["normalized_minus_original"]["ci95"][1]<0 for r in records)
        save_json(folder/"summary.json",{"parents":len(ids_seen),"cells":records,"n_cells_negative_upper95":passed,"fraction":passed/12,
            "fixed_original_B0_and_joint_sensitivity":True,"draws":10000,"refinement_passed":json.loads(chk.read_text())["both_tolerances_met"]})


if __name__=="__main__":
    main()
