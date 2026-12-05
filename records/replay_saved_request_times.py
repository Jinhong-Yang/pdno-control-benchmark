"""Recompute fitted-seed latency quantiles and paired duplicate-command effects from per-request records."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    if os.name=="nt" and not str(root).startswith("\\\\?\\"):
        root=Path("\\\\?\\"+str(root))
    study=root/"runs/horizon_and_estimation"
    sys.path.insert(0,str(study/"scripts"))
    from analyze_request_timing import replay_inputs, summarize, trace

    fixed=replay_inputs(study)
    output=json.loads((root/"records/estimates/complete_request_timing.json").read_text(encoding="utf-8"))
    fits=output["fitted_sessions"];pairs=output["candidate_deduplication"]
    n=output["requests_per_condition"]
    if (len(fits),len(pairs),n)!=(144,36,5000):
        raise ValueError("Unexpected timing design")
    directory=study/"results/request_timing"
    def check(path,row,distinct,original=False):
        reference=dict(row)
        if original:reference.pop("mean_candidates")
        return trace(path,row["raw_sha256"],reference,fixed[row["system"]],n,row["candidates"],distinct)
    recomputed=[];deadline={}
    for row in fits:
        seed=row["seed"];session=row["session"];name=row["condition"]
        if seed==23:
            path=root/"records/request_timing_baseline"/f"session{session}"/(name+".npz")
        else:
            path=directory/f"seed{seed}_session{session}"/(name+"_full.npz")
        measured,_=check(path,row,False,original=seed==23)
        recomputed.append(dict(row,**measured))
        with np.load(path,allow_pickle=False) as data:
            times=data["latency_ns"];record=deadline.setdefault(str(seed),dict(requests=0,over_20ms=0,maximum_ms=0.0))
            record["requests"]+=len(times);record["over_20ms"]+=int((times>20_000_000).sum())
            record["maximum_ms"]=max(record["maximum_ms"],float(times.max())/1e6)
    if summarize(recomputed)!=output["fitted_three_session_ranges"]:
        raise ValueError("Cross-session timing summary differs from the per-request data")
    counts=json.loads((root/"records/estimates/request_deadline_counts.json").read_text(encoding="utf-8"))
    if deadline!=counts["fitted_seeds"]:raise ValueError("20 ms deadline counts differ")
    total=changed=0
    for pair in pairs:
        folder=directory/f"seed{pair['seed']}_session{pair['session']}"
        name=pair["condition"]
        full,original=check(folder/(name+"_full.npz"),pair["full"],False)
        unique,selected=check(folder/(name+"_dedup.npz"),pair["unique"],True)
        different=int(np.any(original!=selected,axis=1).sum())
        if different!=pair["different_outputs"]:raise ValueError("Changed returned commands in "+name)
        for q in ("p50","p99"):
            reduction=1-unique[q+"_ms"]/full[q+"_ms"]
            np.testing.assert_allclose(reduction,pair["fraction_reduction"][q],atol=1e-12,rtol=0)
        total+=n;changed+=different
    print(f"{len(fits)} fitted-model quantile pairs and {len(pairs)} matched full/distinct conditions reproduced.")
    print(f"Different returned commands: {changed} of {total} paired requests.")
    print("Fitted-model requests exceeding 20 ms: "+str({k:v["over_20ms"] for k,v in deadline.items()}))


if __name__=="__main__":
    main()
