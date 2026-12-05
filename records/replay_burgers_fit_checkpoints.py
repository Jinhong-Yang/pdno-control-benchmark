"""Replay complete Burgers development episodes from two archived H200-trained checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def material(root,index,original,tensor):
    matches=[(name,row) for name,row in index.items() if row["original_sha256"]==original
             and bool(row.get("tensor_state_sha256"))==tensor]
    if len(matches)!=1:
        raise ValueError("Expected exactly one matching checkpoint or input population")
    name,row=matches[0]
    file=root/name
    if digest(file)!=row["sha256"]:
        raise ValueError(name)
    return file


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    args=ap.parse_args()
    root=args.root.resolve()
    archive=root/"runs/controlled_evaluation"
    run=root/"runs/horizon_and_estimation"
    sys.path[:0]=[str(run/"scripts"),str(archive/"scripts")]
    import evaluation_v2 as e
    from run_burgers_fit_controls_cpu import CandidateGrid
    from select_burgers_development import closed_loop,numerical_check
    index=json.loads((root/"INPUT_DIGESTS.json").read_text(encoding="utf-8"))
    records=json.loads((root/"STUDY_RECORDS.json").read_text(encoding="utf-8"))["records"]
    summary=json.loads((root/"records/estimates/burgers_matched_cpu.json").read_text(encoding="utf-8"))
    for label in ("normalized_fit_B4_s11_k50","residual0p3_P_s11_k50"):
        path=run/"results/fitted_development_cpu/burgers"/(label+".npz")
        receipt=path.with_suffix(".json")
        source=summary["sources"][label]
        receipt_entry=records[receipt.relative_to(root).as_posix()]
        if (digest(path)!=source["result"] or receipt_entry["original_sha256"]!=source["receipt"]
                or digest(receipt)!=receipt_entry["sha256"]):
            raise ValueError(label)
        meta=json.loads(receipt.read_text(encoding="utf-8"))
        ident=meta["identity"];cell=ident["cell"];batch=ident["batch"]
        if (meta["result_sha256"]!=source["result"] or ident["checkpoint_sha256"]!=source["checkpoint"]
                or batch!=32 or cell["K"]!=50 or ident["n"]!=128 or cell["scale"]!="normalized"):
            raise ValueError(receipt)
        model_path=material(root,index,ident["checkpoint_sha256"],True)
        pop_path=material(root,index,ident["population_sha256"],False)
        model=e.load_controller(cell["kind"],"burgers",ident["seed"],model_path,torch.device("cpu"))
        with np.load(pop_path,allow_pickle=False) as pop:
            data={k:pop[k] for k in ("parent_id","nu","role","disturbance_seed","state_true")}
        ix=np.argsort(data["parent_id"].astype(str),kind="stable")[:batch]
        with threadpool_limits(limits=1):
            numerical_check()
            actual=closed_loop(CandidateGrid(e,cell["K"]),model,data,ix)
        with np.load(path,allow_pickle=False) as expected:
            if set(expected.files)!=set(actual):
                raise ValueError(label)
            for key,values in actual.items():
                ref=expected[key][:batch]
                if key in ("parent_id","actions","selected_index"):
                    match=np.array_equal(values,ref)
                else:
                    match=np.allclose(values,ref,rtol=1.e-9,atol=1.e-11)
                if not match:
                    raise ValueError(f"{label} {key}: replay differed from the saved episodes")
        print(f"{label}: {batch} development parents, 200 actions per parent, component and episode costs verified",flush=True)

if __name__=="__main__":
    main()
