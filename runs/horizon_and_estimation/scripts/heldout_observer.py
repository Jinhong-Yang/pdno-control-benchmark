"""Replay the archived development anchor and extend the matched held-out score."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jread(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def device_status():
    def query(fields, group):
        return subprocess.check_output(["nvidia-smi", "--query-"+group+"="+fields,
                                        "--format=csv,noheader,nounits"], text=True).splitlines()
    gpus = [s.split(", ",2) for s in query("index,uuid,name", "gpu")]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0]
    device = next(g for g in gpus if g[0]==visible or g[1]==visible)
    if "H200" not in device[2]:
        raise RuntimeError("The selected device is not the requested H200: " + device[2])
    procs = [s.split(", ",1) for s in query("gpu_uuid,pid", "compute-apps") if "," in s]
    return device, [pid for uuid,pid in procs if uuid==device[1]]


def jobs(archive, root):
    spec = jread(archive/"config"/"heldout_execution.json")
    popspec = jread(archive/"data"/"heldout_inputs"/"MANIFEST.json")
    original = jread(archive/"config"/"control_protocol.json")["jobs"]
    freeze = jread(archive/"evidence"/"heldout_policy.json")
    cells = []
    for pde in ("burgers","heat"):
        observer = next(c["checkpoint"] for c in original if c["pde"]==pde and c["id"] in
                        ("RSobs_primary_K10_aligned","RSobs_NH_K10_aligned"))
        settings = dict(pde=pde,H=8,K=10,score="aligned",feedback_rollout=False)
        if pde=="burgers":
            cells.append(dict(settings,predictor="RS-learned",id="development_burgers_observer_anchor",
                              cohort="development",n=128,checkpoint=observer))
        pop = next(c for c in popspec["rows"] if c["pde"]==pde and c["role"]=="locked_nominal")
        settings.update(cohort="heldout",n=256,population=pop["path"],population_sha256=pop["sha256"])
        for kind in ("RS-learned","B0-learned","B0-learned-tuned","RS-true"):
            cells.append(dict(settings,id=pde+"_"+kind.lower(),predictor=kind,
                              checkpoint=observer if kind!="RS-true" else None,
                              tuned=freeze["B0_tuned"][pde]))
        for job in spec["jobs"] + spec["aliases"]:
            c = job.get("cell",job.get("alias_cell"))
            if c["pde"]!=pde or c["role_label"]!="locked_nominal":
                continue
            if c["family_label"] not in ("original_P","selected_new_P","original_B4","B0_original","B0_tuned"):
                continue
            if c["design_label"] not in ("selected","single"):
                continue
            ident = pde+"_"+c["family_label"].lower()+("_s"+str(c["seed"]) if c["seed"] is not None else "")
            existing = job.get("existing_cell_id",c["id"])
            matched = c["score"]=="aligned" and c["K"]==10 or c["family_label"].startswith("B0_")
            cell = dict(settings,id=ident,predictor=c["predictor"],checkpoint=c.get("checkpoint"),
                        checkpoint_sha256=c.get("checkpoint_sha256"),seed=c["seed"],family=c["family_label"])
            if matched:
                cell["saved"] = str((archive/"results"/"heldout_records"/pde/(existing+".npz")).relative_to(root))
            cells.append(cell)
        if pde=="burgers":
            key = next(c for c in cells if c["id"]=="burgers_rs-true")
            key["saved"] = str((archive/"results"/"heldout_records"/pde/"RStrue_selected_locked_nominal.npz").relative_to(root))
    return cells


def load_observer(engine, checkpoint, pde, device):
    import torch
    m = engine._Observer(pde)
    engine.load_state_with_normalizer_defaults(m,torch.load(checkpoint,map_location="cpu",weights_only=True)["state_dict"])
    return m.to(device).eval()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--inspect",action="store_true")
    parser.add_argument("--anchor-only",action="store_true")
    parser.add_argument("--batch",type=int,default=64)
    args=parser.parse_args()
    archive=args.archive.resolve()
    root=archive.parents[1]
    cells=jobs(archive,root)
    if args.inspect:
        for cell in cells:
            for k in ("checkpoint","population","saved"):
                if cell.get(k):
                    f=root/cell[k]
                    if not f.is_file():
                        raise FileNotFoundError(f)
                    if cell.get(k+"_sha256") and sha(f)!=cell[k+"_sha256"]:
                        raise ValueError(f)
        print("Inspected",len(cells),"distinct cells;",sum("saved" in c for c in cells),"archived costs reused")
        return
    args.output.mkdir(parents=True,exist_ok=True)
    gpu,running=device_status()
    if running:
        raise SystemExit("H200 occupied by an existing process: "+",".join(running))
    sys.path.insert(0,str(archive/"scripts"))
    import evaluation_v2 as e
    import torch
    from tuned_linear import nominal_lqr_action as modal_lqr
    if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("H200 CUDA runtime unavailable")
    original_b0=e.full_state_b0_action
    sources={p.name:sha(p) for p in (Path(__file__),Path(e.__file__),archive/"src"/"batch_objective.py",
                                       archive/"src"/"tuned_linear.py",Path(e.legacy.__file__))}
    for cell in cells:
        if args.anchor_only and cell["cohort"]!="development":
            continue
        out=args.output/(cell["id"]+".npz")
        receipt=out.with_suffix(".json")
        checkpoint=root/cell["checkpoint"] if cell.get("checkpoint") else None
        checkpoint_sha=sha(checkpoint) if checkpoint else None
        if cell.get("checkpoint_sha256") and checkpoint_sha!=cell["checkpoint_sha256"]:
            raise ValueError(checkpoint)
        _,active=device_status()
        if any(str(pid)!=str(os.getpid()) for pid in active) and len(active)>(1 if torch.cuda.is_initialized() else 0):
            raise SystemExit("Another H200 process is active")
        source=(root/cell["population"] if "population" in cell else e.legacy.source_for(cell["pde"]))
        population_hash=sha(source)
        if cell.get("population_sha256") and cell["population_sha256"]!=population_hash:
            raise ValueError(source)
        if receipt.exists():
            old=jread(receipt)
            assert old["result_sha256"]==sha(out) and old["input_sha256"]==population_hash and old["cell"]==cell
            assert old["code_sha256"]==sources and old["checkpoint_sha256"]==checkpoint_sha
            if "saved" in cell:
                assert old["saved_cost_sha256"]==sha(root/cell["saved"])
            continue
        started=time.perf_counter()
        with np.load(source,allow_pickle=False) as z:
            keys=("parent_id","role","state_true","nu","kappa","decay","goal","goal_step_field","goal_step_tick","disturbance_seed")
            data={k:z[k] for k in keys if k in z}
        ix=np.argsort(data["parent_id"].astype(str),kind="stable")[:cell["n"]]
        ids=data["parent_id"][ix].astype(str)
        assert len(set(ids))==cell["n"]
        saved_hash=None
        if "saved" in cell:
            path=root/cell["saved"]
            saved_hash=sha(path)
            with np.load(path,allow_pickle=False) as z:
                order=np.argsort(z["parent_id"].astype(str),kind="stable")
                assert np.array_equal(ids,z["parent_id"][order].astype(str))
                arrays={"parent_id":ids,"episode_control_cost":z["episode_control_cost"][order]}
        else:
            e.full_state_b0_action=original_b0
            config=cell.copy()
            if cell["predictor"]=="B0-learned-tuned":
                config["predictor"]="B0-learned"
                def tuned(q,pde,material,goal,prev):
                    obs={"sensor_value":q[None],"sensor_mask":np.ones((1,len(q)),bool),"image_valid":False,
                         "goal_field":goal,"material_context":material}
                    return modal_lqr(obs,pde,prev,modes=cell["tuned"]["modes"],input_weight=cell["tuned"]["input_weight"])
                e.full_state_b0_action=tuned
            if cell["predictor"] in ("P","B4"):
                e.MODEL=e.load_controller(cell["predictor"],cell["pde"],cell["seed"],checkpoint,torch.device("cuda"))
            else:
                e.MODEL=load_observer(e,checkpoint,cell["pde"],"cuda") if checkpoint else None
            costs=[]; actions=[]
            for first in range(0,len(ix),args.batch):
                block=e.evaluate_chunk(data,ix[first:first+args.batch],cell["pde"],config)
                costs.append(block["episode_control_cost"])
                actions.append(block["action_applied"])
            arrays={"parent_id":ids,"episode_control_cost":np.concatenate(costs),"action_applied":np.concatenate(actions)}
            e.MODEL=None
            torch.cuda.empty_cache()
        assert np.isfinite(arrays["episode_control_cost"]).all()
        details={}
        if cell["cohort"]=="development":
            with np.load(archive/"results"/"factorial_records"/"burgers"/"B0_archived.npz",allow_pickle=False) as z:
                order=np.argsort(z["parent_id"].astype(str),kind="stable")
                assert np.array_equal(ids,z["parent_id"][order].astype(str))
                base=z["episode_control_cost"][order]
            point=100*(arrays["episode_control_cost"]-base).mean()/base.mean()
            details={"anchor_excess_pp":float(point),"rounded_pass":round(float(point),2)==3.07}
            if not details["rounded_pass"]:
                save_json(args.output/"anchor_failure.json",details)
                raise ValueError(("Historical observer replay differs from the printed value",point))
        tmp=out.with_suffix(".partial.npz")
        np.savez_compressed(tmp,**arrays)
        os.replace(tmp,out)
        record={"cell":cell,"result_sha256":sha(out),"code_sha256":sources,"checkpoint_sha256":checkpoint_sha,
                "input_sha256":population_hash,"saved_cost_sha256":saved_hash,"device":gpu[2],
                "seconds":time.perf_counter()-started,"python":platform.python_version(),"torch":torch.__version__,
                "scope":"Archived 128-point decision grid, K=10, H=8 to match published operator arms; no terminal cost.",
                **details}
        save_json(receipt,record)
        print(cell["id"],"mean",float(arrays["episode_control_cost"].mean()),"seconds",round(record["seconds"],1),details,flush=True)


if __name__=="__main__":
    main()
