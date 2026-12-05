"""Evaluate feasible switching heat references at three predeclared state bounds."""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from threadpoolctl import threadpool_limits

from heat_rollout import HeatPlant, cost_components, plans
from heat_short_forecasts import reference,rate_paths
from run_heat import Observations,sha
from thermal_optimum import CondensedHeat


RATIOS=(.4,.65,.9)
ARMS=("B0","reference_no_penalty","reference_with_penalty")


def recipe():
    return {"ratios":RATIOS,"parents_per_configuration":32,"horizon":8,"plant_and_score_points":256,
            "initial_input":[.4,.4],"initial_field":"nonnegative archived construction, freshly sampled",
            "coefficient_ranges":{"kappa":[.005,.02],"decay":[.2,.5]},
            "forcing_shape":[1.,.45],"upper_bound":"ratio times peak of steady response to (1,.45)",
            "command":"0.95 times ratio times (1,.45) or its reflection, swap at decision 100",
            "goal_peak_over_bound":.95,"observations":"archived delay/dropout stress",
            "screen":"at least 10 percent of no-penalty RS-true parents have events and hard LP avoids at least half of those",
            "event_tolerance":1e-7,"reported_violation":"any lower or upper exceedance at advanced states",
            "arms":list(ARMS)+["hard minimax LP","realized-objective full-information convex QP"],
            "design_pairing":"same 32 exogenous parents across bound ratios; independent from earlier populations"}


def freeze(directory):
    record={"design":recipe(),"codes":{p.name:sha(p) for p in
            [Path(__file__),*(Path(__file__).with_name(k) for k in ("thermal_optimum.py","run_heat.py","heat_rollout.py","heat_short_forecasts.py"))]}}
    packet=(json.dumps(record,sort_keys=True,indent=2)+"\n").encode()
    stamp=directory/"design_freeze.json"
    if not stamp.exists():
        with stamp.open("xb") as f:
            f.write(packet)
    if stamp.read_bytes()!=packet:
        raise RuntimeError("Design or source changed after its freeze")
    return sha(stamp)


def parent(i,ratio):
    from pdno.data.nonnegative_heat import positive_heat_initial
    from pdno.data.generate import _dirichlet_actuators
    label=f"pdno-attainable-bound-development:heat:{i:04d}"
    seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],"big")
    rng=np.random.default_rng(seed)
    kappa=rng.uniform(.005,.02);decay=rng.uniform(.2,.5)
    initial=positive_heat_initial(rng,256)
    off=kappa*257**2
    ab=np.zeros((3,256));ab[1]=2*off+decay;ab[0,1:]=ab[2,:-1]=-off
    shape=np.array([1.,.45])
    if rng.uniform()<.5:
        shape=shape[::-1].copy()
    q=solve_banded((1,1),ab,shape@_dirichlet_actuators(256))
    limit=ratio*q.max()
    first=.95*ratio*q
    second=solve_banded((1,1),ab,.95*ratio*shape[::-1]@_dirichlet_actuators(256))
    if abs(first.max()/limit-.95)>1e-10 or abs(second.max()/limit-.95)>1e-10:
        raise ValueError("Target is not at the specified fraction of the state bound")
    return label,kappa,decay,initial,np.stack((first,second)),limit


def online(engine,p,initial,goals,parent_label,arm):
    q=initial.copy();prev=np.full(2,.4)
    mat=np.array([p.kappa,p.decay,0,1,.1,.02,.16,128],np.float32)
    obs=Observations(engine,parent_label,mat,200,True)
    intercepts=[p.goal_terms(g)[0] for g in goals]
    actions=np.empty((200,2));comps=np.empty((200,4));headroom=np.empty(200);lower=np.empty(200)
    for t in range(200):
        gi=int(t>=100);goal=goals[gi];h=min(8,200-t)
        nominal,_=obs.at(q,t,goal,prev,p,intercepts[gi],False)
        if arm=="B0":
            u=nominal
        else:
            commands,_,_=plans(prev,nominal,h,False,False,prev,-1)
            paths=reference(q,commands,h,p.r,p.c,p.inverse,p.forcing)
            vals,_=rate_paths(paths,commands,prev,goal,p.bound,float(10 if arm=="reference_with_penalty" else 0),0.)
            u=commands[np.argmin(vals)]
        q=p.scipy_step(q,u)
        comps[t]=cost_components(q,u,prev,goal,p.bound)
        headroom[t]=p.bound-q.max();lower[t]=q.min()
        actions[t]=u;obs.actions.append(u.copy());prev=u
    return {arm+"_actions":actions,arm+"_components":comps.sum(axis=0),arm+"_cost":comps.sum(),
            arm+"_upper_distance":headroom.min(),arm+"_lower_distance":lower.min(),
            arm+"_max_exceedance":max(0.,-headroom.min(),-lower.min()),
            arm+"_event":min(headroom.min(),lower.min()) < -1e-7}


def work(job):
    archive,folder,immutable,i,ratio=job
    sys.path.insert(0,str(archive/"scripts"))
    import evaluation_v2 as engine
    from pdno.controllers.linear import _heat_gain
    out=folder/f"ratio_{round(100*ratio):02d}_parent_{i:03d}.npz"
    if out.exists():
        with np.load(out,allow_pickle=False) as z:
            assert str(z["design_sha256"])==immutable
        return
    with threadpool_limits(limits=1):
        label,kappa,decay,init,goals,bound=parent(i,ratio)
        plant=HeatPlant(kappa,decay,bound,_heat_gain)
        results={"id":label,"ratio":ratio,"kappa":kappa,"decay":decay,"initial":init,"goals":goals,"upper_bound":bound,
                 "design_sha256":immutable}
        for arm in ARMS:
            results.update(online(engine,plant,init,goals,label,arm))
        target=np.repeat(goals,100,axis=0)
        model=CondensedHeat(kappa,decay,init,target,bound)
        results.update(model.checked())
        tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**results);os.replace(tmp,out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path);ap.add_argument("output",type=Path);ap.add_argument("--workers",type=int,default=3)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    freeze_sha=freeze(a.output);start=time.perf_counter()
    jobs=[(a.archive.resolve(),a.output.resolve(),freeze_sha,i,ratio) for i in range(32) for ratio in RATIOS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,_ in enumerate(pool.map(work,jobs),1):
            if i%12==0:
                print("completed",i,"of",len(jobs),flush=True)
    summary=[]
    for ratio in RATIOS:
        files=sorted(a.output.glob(f"ratio_{round(100*ratio):02d}_parent_*.npz"))
        assert len(files)==32
        rows=[]
        for f in files:
            with np.load(f,allow_pickle=False) as z:
                event=bool(z["reference_no_penalty_event"])
                rows.append((event,bool(z["lp_bounds"][1]<=1e-7),*[float(z[k+"_upper_distance"]) for k in ARMS],
                             *[float(z[k+"_cost"]-z["valid_cost_lower_bound"]) for k in ARMS]))
        m=np.array(rows);events=int(m[:,0].sum());avoided=int(np.sum((m[:,0]>0)&(m[:,1]>0)))
        summary.append({"ratio":ratio,"n":32,"offline_feasible":int(m[:,1].sum()),"penalty_off_events":events,
                        "avoided_by_witness":avoided,"active":bool(events>=.1*32 and avoided>=.5*events),
                        "upper_distance_quantiles_0_25_50_75_100":np.quantile(m[:,2:5],[0,.25,.5,.75,1],axis=0).T.tolist(),
                        "mean_cost_gap_above_certified_lower_bound":m[:,5:].mean(0).tolist(),
                        "result_sha256":{f.name:sha(f) for f in files}})
    summary={"design_sha256":freeze_sha,"arms":list(ARMS),"configurations":summary,"seconds":time.perf_counter()-start}
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print([(s["ratio"],s["penalty_off_events"],s["offline_feasible"],s["active"]) for s in summary["configurations"]])


if __name__=="__main__":
    main()
