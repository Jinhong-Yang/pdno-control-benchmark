"""Choose process variance on the archived 64 validation parents per system."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from modal_estimator import replay
from run_heat import sha


def load(path,limit,noiseless):
    with np.load(path,allow_pickle=False) as z:
        ix=np.argsort(z["parent_id"].astype(str))[:limit]
        keys=["parent_id","state_true","action_applied","nu","kappa","decay"]
        if not noiseless:
            keys+=["sensor_value","sensor_mask","sensor_capture_time","sensor_receive_time"]
        d={k:z[k][ix] for k in keys if k in z}
    assert len(set(d["parent_id"].astype(str)))==limit
    return d


def dump(path,obj):
    temp=path.with_suffix(".partial.json");temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["fit","check"])
    parser.add_argument("plant",choices=["burgers","heat"])
    parser.add_argument("population",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args();path=args.output
    path.mkdir(parents=True,exist_ok=True);selection=path/(args.plant+"_frozen.json")
    selection_hash={"estimator":sha(Path(__file__).with_name("modal_estimator.py")),"runner":sha(Path(__file__))}
    primary=8 if args.plant=="burgers" else 16
    is_check=args.mode=="check"
    if is_check:
        settings=json.loads(selection.read_text())
        assert settings["source_sha256"]==selection_hash
    data=load(args.population,128 if is_check else 64,is_check)
    source=sha(args.population)
    if is_check:
        assert not set(data["parent_id"].astype(str)).intersection(settings["validation_parents"])
        assert data["state_true"].shape[1]>=201
        data["state_true"]=data["state_true"][:,:200]
    rows=[]
    orders=([primary,16] if is_check and args.plant=="burgers" else [primary])
    values=[settings["chosen_process_variance"]] if is_check else [1e-10,1e-8,1e-6,1e-4]
    began=time.perf_counter()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=args.workers) as pool:
        for num in orders:
            for variance in values:
                raw=np.stack(list(pool.map(lambda i:replay(data,i,args.plant,num,variance,is_check),range(len(data["parent_id"])))))
                name=f"{args.plant}_{args.mode}_{num}_{variance:g}.npz"
                np.savez_compressed(path/name,diagnostics=raw,parent_id=data["parent_id"])
                rows.append({"order":num,"variance":variance,"pooled_nrmse":float(np.sqrt(raw[:,0].sum()/raw[:,2].sum())),
                             "mean_parent_nrmse":float(np.mean(np.sqrt(raw[:,0]/raw[:,2]))),
                             "parents_ever_within_1p1_truncation":int(raw[:,3].sum()),
                             "parents_terminal_within_1p1_truncation":int(raw[:,5].sum()),
                             "terminal_error_ratio_quantiles":np.quantile(raw[:,6],[0,.5,1]).tolist(),
                             "sensor_matrix_rank":int(raw[0,7]),"dimension":int(raw[0,8]),"raw_sha256":sha(path/name)})
                print(args.plant,args.mode,num,variance,rows[-1]["mean_parent_nrmse"],flush=True)
    result={"selection_loss":"mean scenario relative space-time L2 error on 64 validation parents",
            "source_sha256":selection_hash,"population_sha256":source,"measurement_variance":.01**2,
            "process_covariance":"selected scalar variance times identity per control step","lag":8,
            "seconds":time.perf_counter()-began,"rows":rows}
    if is_check:
        result["selection_sha256"]=sha(selection);result["scenarios"]=len(data["parent_id"])
        dump(path/(args.plant+"_noiseless.json"),result)
    else:
        best=min(rows,key=lambda v:(v["mean_parent_nrmse"],v["variance"]))
        result.update(chosen_process_variance=best["variance"],validation_parents=data["parent_id"].astype(str).tolist())
        if selection.exists():
            prior=json.loads(selection.read_text())
            assert {k:v for k,v in prior.items() if k!="seconds"}=={k:v for k,v in result.items() if k!="seconds"}
        else:
            dump(selection,result)


if __name__=="__main__":
    main()
