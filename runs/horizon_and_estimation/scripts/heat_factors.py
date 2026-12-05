"""Development factorial with independent parents in each heat parameter cell."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from threadpoolctl import threadpool_limits

from heat_rollout import HeatPlant
from run_heat import episode, sha


def inputs(decay, horizon, level, count, engine):
    import hashlib
    from pdno.controllers.linear import _heat_gain
    from pdno.data.generate import _dirichlet_actuators
    from pdno.data.nonnegative_heat import positive_heat_initial
    rows, generation = [], []
    for i in range(count):
        parent = f"pdno-heat-factor-development:r{decay:.1f}:h{horizon}:s{level:.1f}:parent{i:03d}"
        seed = int.from_bytes(hashlib.sha256(parent.encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        kappa = rng.uniform(.005,.02)
        initial = positive_heat_initial(rng, 256)
        plant = HeatPlant(kappa, decay, engine.QMAX_HEAT, _heat_gain)
        stencil = kappa*257**2
        ab = np.zeros((3,256))
        ab[0,1:] = ab[2,:-1] = -stencil
        ab[1] = 2*stencil + decay
        forcing = _dirichlet_actuators(256)
        def target():
            draws = 0
            while True:
                command = level*rng.uniform(.5,1.,2)
                field = solve_banded((1,1),ab,command@forcing,check_finite=False)
                if np.max(field)<=.95*engine.QMAX_HEAT:
                    return field, command, draws
                draws += 1
                if draws > 10000:
                    raise ValueError(("No admissible target drawn", parent))
        goal, command, redraws = target()
        change = i%2==0
        if change:
            second, next_command, second_redraws = target()
        else:
            second, next_command, second_redraws = goal.copy(), command.copy(), 0
        s_mean = (np.mean(command)+np.mean(next_command))/2
        mismatch = (np.linalg.norm(plant.goal_terms(goal)[1]-command)+
                    np.linalg.norm(plant.goal_terms(second)[1]-next_command))/2
        rows.append({"parent_id":parent, "role":"development", "initial":initial, "kappa":kappa,
                     "decay":decay, "goal":goal, "goal_step_field":second, "goal_step_tick":100 if change else -1})
        generation.append([s_mean,*command,*next_command,redraws,second_redraws,mismatch,
                           kappa*np.pi**2+decay,horizon*.02*(kappa*np.pi**2+decay)])
    return {k:np.stack([v[k] for v in rows]) for k in rows[0]}, np.array(generation)


def one_job(args):
    archive, target, decay, horizon, level = args
    sys.path.insert(0,str(archive/"scripts"))
    import evaluation_v2 as engine
    label = f"decay_{decay:.1f}_horizon_{horizon}_input_{level:.1f}".replace(".","p")
    out, meta = target/(label+".npz"), target/(label+".json")
    hashes = {p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("run_heat.py"),Path(__file__).with_name("heat_rollout.py"))}
    if meta.exists():
        rec = json.loads(meta.read_text())
        assert rec["sha256"] == sha(out) and rec["code_sha256"] == hashes
        return label, "verified"
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        data, params = inputs(decay,horizon,level,64,engine)
        saved = dict(data)
        saved["generation"] = params
        arms = [("base_observed","realized","none"),("true_state","original","none"),
                ("true_state","normalized","none"),("true_state","original","tail"),("true_state","normalized","tail")]
        for pred, score, remedy in arms:
            cfg = {"predictor":pred,"score":score,"remedy":remedy,"horizon":horizon}
            rows = [episode(engine,None,data,i,cfg,200) for i in range(64)]
            prefix = "base" if pred=="base_observed" else score+"_"+remedy
            for key in ("episode_cost","cost_components","bound_fraction","selected_type","open_loop_relative_error"):
                saved[prefix+"_"+key] = np.stack([r[key] for r in rows])
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **saved)
    os.replace(tmp,out)
    rec = {"decay":decay,"horizon":horizon,"input_level":level,"counts":64,"sha256":sha(out),
           "code_sha256":hashes,"device":"CPU","seconds":time.perf_counter()-started,
           "generation_columns":["mean_steady_input_over_active_targets","u1_first","u2_first","u1_second","u2_second",
                                 "redraws_first","redraws_second","modal_input_l2_error","lambda1","r"],
           "cohort":"development","goal_switches":32,"score_information":"current goal","plant_and_score_grid":256}
    temp = meta.with_suffix(".partial.json")
    temp.write_text(json.dumps(rec,indent=2), encoding="utf-8")
    os.replace(temp,meta)
    return label, round(rec["seconds"],1)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("archive",type=Path)
    arg.add_argument("output",type=Path)
    arg.add_argument("--workers",type=int,default=4)
    args=arg.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(args.archive.resolve(),args.output.resolve(),rho,h,s) for rho in (.2,.5,1.,2.,4.)
          for h in (2,4,8,16,32) for s in (.3,.6,.9)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(one_job,jobs),1):
            print(i,"of",len(jobs),*result,flush=True)


if __name__=="__main__":
    main()
