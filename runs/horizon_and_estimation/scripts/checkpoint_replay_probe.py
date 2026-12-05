"""Replay a saved factorized heat model on two fixed held-out scenarios under two decision scores."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits


def evaluate(archive, study):
    sys.path[:0]=[str(study/"scripts"),str(archive/"scripts")]
    import evaluation_v2 as e
    from evaluate_confirmation import inputs, raw_group
    config=archive/"evidence/heldout_policy.json"
    model=next(v for v in json.loads(config.read_text())["original_models"]["heat_P"] if v["seed"]==11)
    m=e.load_controller("P","heat",11,archive.parents[1]/model["checkpoint"],torch.device("cpu"))
    data,ids=inputs(e,"heat",archive/"data/heldout_inputs/heat_locked_nominal.npz",2)
    rows={"parent_id":ids}
    with threadpool_limits(limits=1):
        for ending in ("none","tail"):
            cell=dict(kind="P",K=10,H=8,scale="normalized",ending=ending)
            values=raw_group(e,"heat",data,np.arange(len(ids)),cell,m,None,None)
            rows[ending+"_episode_cost"]=values["episode_cost"]
            rows[ending+"_components"]=values["components"]
            rows[ending+"_actions"]=values["actions"]
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("study",type=Path)
    modes=ap.add_mutually_exclusive_group(required=True);modes.add_argument("--reference",type=Path);modes.add_argument("--verify",type=Path)
    a=ap.parse_args();values=evaluate(a.archive.resolve(),a.study.resolve())
    if a.reference:
        with a.reference.open("xb") as output:np.savez_compressed(output,**values)
    else:
        with np.load(a.verify,allow_pickle=False) as z:
            if set(z)!=set(values) or not np.array_equal(z["parent_id"],values["parent_id"]):
                raise ValueError("Checkpoint replay populations differ")
            for name,val in values.items():
                if name=="parent_id":continue
                if not np.allclose(z[name],val,rtol=1e-8,atol=1e-9):
                    raise ValueError(("Checkpoint replay failed",name,np.max(np.abs(z[name]-val))))
        print("Matched all applied actions, component costs and episode costs for two held-out parents and two scores.")


if __name__=="__main__":main()
