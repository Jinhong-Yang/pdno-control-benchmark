"""Independent CPU execution of the fixed low-viscosity policy, grid and ranking comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from burgers_continuation import Stream
from check_low_viscosity_feedback import load_once, pulse, trajectory
from heldout_observer import save_json, sha
from low_viscosity_resolution import PLANTS, SCORES, SEEDS, TICKS, VISCOSITIES, compare_ranking, layout, selection, snapshots, spatial_grid, values
from select_burgers_development import Plant


class ReferenceForecast:
    def __init__(self, nu, points, count):
        self.plant = Plant(np.repeat(nu, count), points)

    def __call__(self, initial, commands, horizon):
        batch, count, _ = commands.shape
        field = np.repeat(initial, count, axis=0)
        held = commands.reshape(-1, 2)
        states = []
        for _ in range(horizon):
            field = self.plant.advance(field, held, 0.)
            states.append(field.reshape(batch, count, -1))
        return np.stack(states, axis=2)


def read_npz(path):
    with np.load(path, allow_pickle=False) as source:
        return {k:source[k] for k in source.files}


def input_arrays(archive, directory):
    report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    plan = report["plan"]
    path = Path(__file__).resolve().parents[1] / "inputs/shift_initials.npz"
    if not (sha(path)==plan["source_sha256"] and
            sha(directory/"common_feedback.npz")==report["result_sha256"]["common_feedback.npz"]):
        raise ValueError("Changed coefficient-shift source or common feedback record")
    with np.load(path, allow_pickle=False) as z:
        ix, nu = selection(z["parent_id"], z["nu"])
        ids, initial, seeds = z["parent_id"][ix].astype(str), z["state_true"][ix,0], z["disturbance_seed"][ix]
    if ids.tolist()!=plan["ids"] or nu.tolist()!=plan["assigned_viscosity"]:
        raise ValueError("Independent and original parent selections differ")
    return ids, initial, seeds, nu, report


@torch.inference_mode()
def control(e, root, ids, initial, seeds, nu, method, score, seed, checkpoints):
    batch = len(ids)
    plant = Plant(nu)
    stream = Stream(e, ids, ["locked_coefficient_ood"]*batch, layout(nu))
    q, previous = initial.astype(np.float64), np.zeros((batch,2))
    disturbance = pulse(e, seeds, 256)
    x, tau = e._grid("burgers", torch.device("cpu"))
    reference = ReferenceForecast(nu, 256, 10) if method=="RS" else None
    if method=="P":
        path = root / f"experiments/operator_benchmark/runs/confirmatory_v3_training/burgers/P_s{seed}.pt"
        if sha(path)!=checkpoints[str(seed)]:
            raise ValueError(path)
        model = e.load_controller("P","burgers",seed,path,torch.device("cpu"))
    costs, history = np.zeros((batch,4)), []
    for tick in range(200):
        h = min(8, 200-tick)
        obs, nominal = stream.observe(q, tick, previous)
        commands = np.stack([e.candidates("burgers",p.astype(np.float32),a.astype(np.float32),10) for p,a in zip(previous,nominal)])
        if reference is None:
            inputs = {key:torch.as_tensor(np.stack([v[key] for v in obs])) for key in e.OBS_KEYS}
            fields = model(inputs, torch.as_tensor(commands),x,tau).numpy()[:,:,:h]
        else:
            fields = spatial_grid(reference(q, commands, h), 128)
        score_values = values(fields, commands, previous, score=="original")
        u = commands[np.arange(batch),score_values.argmin(1)]
        q = plant.advance(q, u, disturbance if tick==100 else 0.)
        ud = u.astype(np.float64)
        costs += np.column_stack(((q**2).mean(1),.01*(ud**2).sum(1),.05*((ud-previous.astype(np.float64))**2).sum(1),
                                  10*(np.maximum(np.abs(q)-1.2,0.)**2).mean(1)))
        for hist, action in zip(stream.actions,u):
            hist.append(action.copy())
        history.append(u)
        previous = u
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite reference-control replay")
    return dict(parent_id=ids, actions=np.stack(history,axis=1), components=costs)


def reference_scores(e, ids, nu, base, points, count):
    q, cmd, previous, _, parents, ticks = snapshots(e,ids,nu,base["states"],base["actions"],count)
    row_nu = np.tile(nu,len(TICKS))
    sets = {m:[] for m in SCORES}
    for lo in range(0,len(q),8):
        sl = slice(lo,lo+8)
        forecast = ReferenceForecast(row_nu[sl],points,count)
        full = forecast(spatial_grid(q[sl],points),cmd[sl],8)
        for m in SCORES:
            native = spatial_grid(full,m)
            sets[m].append(np.stack([values(native,cmd[sl],previous[sl],original) for original in (True,False)]))
    return dict(parent_id=parents,tick=ticks,commands=cmd,**{f"s{m}":np.concatenate(v,axis=1) for m,v in sets.items()})


def worker(job):
    archive,directory,task,args,identity = job
    destination = directory / "full"
    sys.path.insert(0,str(archive/"scripts"))
    import evaluation_v2 as e

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        ids,initial,seeds,nu,report = input_arrays(archive,directory)
        if task=="control":
            method,score,seed=args
            name=f"control_{method}_{score}_{seed}"
            load_once(destination,name,identity,
                      lambda:control(e,archive.parents[1],ids,initial,seeds,nu,method,score,seed,report["plan"]["checkpoints"]))
        elif task=="reference_scores":
            points,count=args
            name=f"reference_scores_{points}_{count}"
            base=read_npz(directory/"common_feedback.npz")
            load_once(destination,name,identity,lambda:reference_scores(e,ids,nu,base,points,count))
        else:
            method,score,seed,points=args
            name=f"fixed_{method}_{score}_{seed}_{points}"
            label=f"control_{method}_{score}_{seed}"
            control_path=destination/(label+".npz")
            rec=json.loads(control_path.with_suffix(".json").read_text(encoding="utf-8"))
            if rec["identity"]!=identity or rec["result_sha256"]!=sha(control_path):
                raise ValueError(control_path)
            saved=read_npz(control_path)
            if not np.array_equal(saved["parent_id"],ids):
                raise ValueError("Wrong playback order")
            replay=load_once(destination,name,dict(identity,action_record_sha256=rec["result_sha256"]),
                             lambda:dict(parent_id=ids,components=trajectory(e,ids,initial,nu,seeds,points,saved["actions"].astype(np.float64))))
            if points==256:
                np.testing.assert_allclose(replay["components"],saved["components"],atol=1e-12,rtol=0)
    return name


def summarize(archive,directory,controls):
    destination=directory/"full"
    ids,_,_,nu,report=input_arrays(archive,directory)
    selection_masks=[("both",np.ones(len(ids),bool))]+[(str(x),nu==x) for x in VISCOSITIES]
    excess={}
    for points in PLANTS:
        base=read_npz(directory/f"fixed_actions_{points}.npz")
        if not np.array_equal(base["parent_id"],ids):
            raise ValueError("Baseline parent order changed")
        denom=base["components"].sum(1)
        costs={}
        for kind,score,seed in controls:
            saved=read_npz(destination/f"fixed_{kind}_{score}_{seed}_{points}.npz")
            if not np.array_equal(saved["parent_id"],ids):
                raise ValueError("Reference parent order changed")
            costs.setdefault(kind+"_"+score,[]).append(saved["components"].sum(1))
        excess[str(points)]={}
        for label,arms in costs.items():
            delta=np.mean(arms,axis=0)-denom
            excess[str(points)][label]={name:float(100*delta[take].mean()/denom[take].mean()) for name,take in selection_masks}
    changes=[abs(block[arm][name]-excess["1024"][arm][name])
             for block in excess.values() for arm in block for name,_ in selection_masks]
    rows=list(report["learned_ranking_cells"])
    for count in (10,50):
        fitted_file=directory/f"fitted_scores_{count}.npz"
        if sha(fitted_file)!=report["result_sha256"][fitted_file.name]:
            raise ValueError(fitted_file)
        fitted=read_npz(fitted_file)
        reference=read_npz(destination/f"reference_scores_1024_{count}.npz")
        for points in PLANTS:
            raw=read_npz(destination/f"reference_scores_{points}_{count}.npz")
            for key in ("commands","parent_id","tick"):
                if not np.array_equal(raw[key],fitted[key]) or not np.array_equal(raw[key],reference[key]):
                    raise ValueError("The predictors must rank the same causal requests")
            for m in SCORES:
                for j,scale in enumerate(("original","normalized")):
                    for name,mask in selection_masks:
                        take=np.tile(mask,len(TICKS))
                        stats=compare_ranking(reference["s512"][j,take],raw[f"s{m}"][j,take],raw["commands"][take])
                        rows.append(dict(predictor="RS-true",K=count,plant=points,score_grid=m,scale=scale,viscosity=name,**stats))
    lowest=min(row["agreement"] for row in rows if row["viscosity"]=="both" and row["agreement"] is not None)
    result=dict(device="CPU",parents=len(ids),control_horizon=8,control_candidates=10,snapshots=len(ids)*len(TICKS),
                excess_cost_by_grid=excess,max_absolute_cost_change_pp=max(changes),rankings=rows,
                minimum_pooled_non_tie_agreement=lowest,both_tolerances_met=bool(max(changes)<=.25 and lowest>=.95),
                sources=report["plan"],source_sha256=sha(Path(__file__)),
                result_sha256={f.name:sha(f) for f in sorted(destination.glob("*.npz"))})
    save_json(destination/"summary.json",result)
    print("All matched controls and reference rankings: maximum change",max(changes),"pp, minimum agreement",lowest,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    archive=args.archive.resolve()
    directory=args.run.resolve()/"results/low_viscosity_reference_cpu"
    (directory/"full").mkdir(exist_ok=True)
    identity=dict(source_sha256=sha(Path(__file__)),feedback_study_sha256=sha(directory/"summary.json"),
                  reference_plant="CPU batched real FFT split integrator; 80 substeps per control interval",
                  fixed_action_horizon=8,candidates=10,device="CPU")
    controls=[(kind,score,seed) for kind in ("RS","P") for score in ("original","aligned")
              for seed in ((None,) if kind=="RS" else SEEDS)]
    first=[(archive,directory,"control",v,identity) for v in controls]
    first.extend((archive,directory,"reference_scores",(n,k),identity) for k in (10,50) for n in PLANTS)
    second=[(archive,directory,"replay",(*v,n),identity) for v in controls for n in PLANTS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in (first,second):
            for name in pool.map(worker,group):
                print(name,flush=True)
    summarize(archive,directory,controls)


if __name__=="__main__":
    main()
