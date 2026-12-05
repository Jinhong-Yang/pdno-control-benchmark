"""Generate the six independent populations after verifying the complete, identified policy freeze."""
import argparse
import datetime
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

from confirmation_design import STRATA, SYSTEMS, verify_freeze
from heldout_observer import sha


def initial(meta,system):
    import sample_heldout_inputs as prior
    if system=="burgers" or meta["split"]=="locked_nominal" or meta["role_index"]%2:
        return prior.initial_record(meta,system)
    # Preserve the coefficient and first-goal draws of the archived generator in every stratum.
    # The second goal is independently drawn at the next position in that same RNG stream.
    from pdno.data.generate import _rng_for,draw_heat_kappa,_dirichlet_actuators
    from pdno.data.nonnegative_heat import positive_heat_initial
    record=prior.initial_record(meta,system);rng=_rng_for(meta["parent_id"]);n=256
    k=draw_heat_kappa(meta,rng);rho=rng.uniform(.2,.5);q=positive_heat_initial(rng,n)
    rng.uniform(-.1,.1,size=(200,2));basis=_dirichlet_actuators(n);r=k*(n+1)**2
    ab=np.zeros((3,n));ab[0,1:]=-r;ab[1]=2*r+rho;ab[2,:-1]=-r
    current=solve_banded((1,1),ab,rng.uniform(.25,.65,2)@basis)
    if not np.array_equal(current.astype(np.float32),record["goal"]) or not np.array_equal(q.astype(np.float32),record["state_true"][0]):
        raise ValueError("Initial-state or original-goal reproduction failed")
    record["goal_step_field"]=solve_banded((1,1),ab,rng.uniform(.25,.65,2)@basis).astype(np.float32)
    record["goal_step_tick"]=np.int16(100)
    return record


def records(namespace,system,stratum,n,seen):
    ids=[];metadata=[];values=[]
    for i in range(n):
        pid=f"{namespace}:{system}:{stratum}:{i:06d}"
        if pid in seen:raise ValueError(f"Parent overlap: {pid}")
        seen.add(pid);ids.append(pid)
        h=int.from_bytes(hashlib.sha256(pid.encode()).digest()[:7],"big")
        meta=dict(parent_id=pid,split=stratum,role_index=i,initial_condition_seed=h,physical_parameter_seed=h+1,disturbance_seed=h+2)
        metadata.append(meta);values.append(initial(meta,system))
    arrays={k:np.stack([v[k] for v in values]) for k in values[0]}
    arrays.update(parent_id=np.array(ids),role=np.array([stratum]*n),role_index=np.arange(n))
    for key in ("initial_condition_seed","physical_parameter_seed","disturbance_seed"):
        arrays[key]=np.array([m[key] for m in metadata],dtype=np.int64)
    if arrays["state_true"].shape!=(n,1,256) or not all(np.isfinite(a).all() for a in arrays.values() if a.dtype.kind in "fi"):
        raise ValueError("Invalid initial population")
    if system=="heat":
        ticks=arrays["goal_step_tick"]
        if np.count_nonzero(ticks==100)!=n//2 or np.count_nonzero(ticks==-1)!=n//2 or arrays["state_true"].min()<0:
            raise ValueError("Unbalanced heat target schedules or invalid initial state")
    return arrays


def prior_ids(root,archive,run):
    files=set()
    for base in (root/"experiments/operator_benchmark/data",root/"runs/operator_models/data"):
        files.update(base.rglob("trajectories.npz"))
    files.update((archive/"data/heldout_inputs").glob("*.npz"))
    for sub in ("heat_factors","reaction_diffusion","attainable_bounds","burgers_factorial","burgers_bounds","estimators","heldout_observer"):
        files.update((run/"results"/sub).rglob("*.npz"))
    ids=set()
    for f in files:
        with np.load(f,allow_pickle=False) as z:
            if "parent_id" in z:
                ids.update(np.atleast_1d(z["parent_id"]).astype(str))
            elif f.parent.name=="attainable_bounds" and "id" in z:
                ids.update(np.atleast_1d(z["id"]).astype(str))
    if not ids:raise ValueError("The archived parent roster is absent")
    return ids


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("--freeze-sha256",required=True);a=ap.parse_args()
    archive=a.archive.resolve();run=a.run.resolve();root=archive.parents[1];sys.path.insert(0,str(archive/"scripts"))
    freeze,spec=verify_freeze(root,run)
    if sha(freeze)!=a.freeze_sha256:raise ValueError("Unexpected pre-generation fingerprint")
    if spec["strata"]!=STRATA:raise ValueError("Frozen strata differ from generator")
    dest=run/"data/confirmation"
    if dest.exists():raise FileExistsError("The confirmation population already exists")
    dest.parent.mkdir(exist_ok=True,parents=True)
    stage=Path(tempfile.mkdtemp(prefix="building_confirmation_",dir=dest.parent))
    seen=prior_ids(root,archive,run);before=len(seen);rows=[]
    for system in SYSTEMS:
        for stratum,n in STRATA.items():
            a=records(spec["namespace"],system,stratum,n,seen)
            f=stage/(system+"_"+stratum+".npz");np.savez_compressed(f,**a)
            ids=a["parent_id"].tolist()
            rows.append(dict(system=system,stratum=stratum,n=n,file=f.name,sha256=sha(f),
                         parent_list_sha256=hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest(),
                         switched_heat_goals=int(np.sum(a["goal_step_tick"]==100)) if system=="heat" else None))
    if len(seen)-before!=1024:raise ValueError("Incorrect number of independent parents")
    manifest=dict(status="generated after policy freeze",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  archive_parents_checked=before,new_parents=1024,policy_sha256=sha(freeze),generator_sha256=sha(__file__),rows=rows)
    (stage/"MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    os.rename(stage,dest)
    print("Generated",len(seen)-before,"independent parents",sha(dest/"MANIFEST.json"))


if __name__=="__main__":main()
