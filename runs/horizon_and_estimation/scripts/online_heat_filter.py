"""Compare a sensor-only filter under modal feedback and reference planning."""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from heat_rollout import HeatPlant,advance,base_action,cost_components,planned_scores,plans
from modal_estimator import FixedLagFilter,ModalDynamics
from run_heat import Observations,load_inputs,sha


def trajectory(e,data,i,variance,arm):
    from pdno.controllers.linear import _heat_gain
    pid=str(data["parent_id"][i]);k=float(data["kappa"][i]);rho=float(data["decay"][i])
    plant=HeatPlant(k,rho,e.QMAX_HEAT,_heat_gain)
    q=data["initial"][i].astype(float);nxt=np.empty_like(q)
    goals=(data["goal"][i].astype(float),data["goal_step_field"][i].astype(float))
    terms=[plant.goal_terms(g) for g in goals]
    switch=int(data["goal_step_tick"][i])
    filt=FixedLagFilter(ModalDynamics("heat",(k,rho),16),variance)
    obs=Observations(e,pid,np.array([k,rho,0,1,.1,.02,.16,128],np.float32),200,False)
    prev=np.ones(2)*.4
    costs=np.zeros((200,4));actions=np.zeros((200,2));error=np.zeros(200);norm=np.zeros(200);indices=np.full(200,-1)
    for t in range(200):
        gi=int(switch>=0 and t>=switch)
        goal=goals[gi];intercept,steady=terms[gi]
        nominal,_=obs.at(q,t,goal,prev,plant,intercept,False)
        cap=obs.schedule["sensor_capture"][t];mask=cap>=0
        y=np.zeros(16);idx=np.flatnonzero(mask)
        y[idx]=obs.sensor[cap[idx],idx]
        estimate=filt.update(t,y,cap,mask,prev)
        error[t]=np.sum((estimate-q)**2);norm[t]=np.sum(q*q)
        if arm=="feedback":
            u=base_action(estimate,prev,intercept,plant.feedback)
        else:
            h=min(8,200-t);cmds,holds,_=plans(prev,nominal,h,False,False,prev,-1)
            values,acts=planned_scores(estimate,prev,cmds,holds,h,200-t,arm=="continuation",goal,intercept,
                  steady,False,0.,plant.bound,plant.r,plant.c,plant.inverse,plant.forcing,plant.feedback)
            best=int(np.argmin(values));indices[t]=best;u=acts[best]
        advance(q,nxt,u,plant.r,plant.c,plant.inverse,plant.forcing)
        costs[t]=cost_components(nxt,u,prev,goal,plant.bound)
        actions[t]=u;obs.actions.append(u.copy());prev=u;q,nxt=nxt,q
    return dict(episode_cost=costs.sum(),cost_components=costs.sum(axis=0),action=actions,selected_index=indices,
                squared_state_error=error.sum(),squared_true_state=norm.sum())


def run_group(job):
    archive,pop,selection,output,lo,hi,fingerprint=job
    sys.path.insert(0,str(archive/"scripts"));import evaluation_v2 as e
    data=load_inputs(pop,128)
    frozen=json.loads(selection.read_text())
    assert frozen["process_covariance"] and frozen["lag"]==8 and frozen["chosen_process_variance"]>0
    with threadpool_limits(limits=1):
        for i in range(lo,hi):
            out=output/f"parent_{i:03d}.npz"
            if out.exists():
                with np.load(out,allow_pickle=False) as z:
                    assert str(z["fingerprint"])==fingerprint and str(z["parent_id"])==str(data["parent_id"][i])
                continue
            saved={"parent_id":data["parent_id"][i],"fingerprint":fingerprint}
            for arm in ("feedback","truncated","continuation"):
                for key,val in trajectory(e,data,i,frozen["chosen_process_variance"],arm).items():
                    saved[arm+"_"+key]=val
            tmp=out.with_suffix(".partial.npz");np.savez_compressed(tmp,**saved);os.replace(tmp,out)
    return lo,hi


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("population",type=Path)
    ap.add_argument("run",type=Path);ap.add_argument("--workers",type=int,default=4)
    a=ap.parse_args();output=a.run/"results/heat_filter_control";output.mkdir(exist_ok=True,parents=True)
    sel=a.run/"results/estimators/heat_frozen.json"
    sources={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("modal_estimator.py"),
             Path(__file__).with_name("run_heat.py"),Path(__file__).with_name("heat_rollout.py"),sel,a.population)}
    fingerprint=json.dumps(sources,sort_keys=True)
    jobs=[(a.archive.resolve(),a.population.resolve(),sel.resolve(),output,i,min(i+8,128),fingerprint) for i in range(0,128,8)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for lo,hi in pool.map(run_group,jobs):
            print("verified",lo,hi,flush=True)
    vals={};ids=[]
    for path in sorted(output.glob("parent_*.npz")):
        with np.load(path,allow_pickle=False) as z:
            ids.append(str(z["parent_id"]))
            for arm in ("feedback","truncated","continuation"):
                vals.setdefault(arm,[]).append(float(z[arm+"_episode_cost"]))
    def previous(arm):
        f=a.run/"results/heat_development"/(arm+".npz")
        with np.load(f,allow_pickle=False) as z:
            assert ids==z["parent_id"].astype(str).tolist()
            return z["episode_cost"]
    base=previous("base_observed_realized_none_h8")
    denpath=a.archive/"results/factorial_records/heat/B0_archived.npz"
    with np.load(denpath,allow_pickle=False) as z:
        ix=np.argsort(z["parent_id"].astype(str),kind="stable")
        assert ids==z["parent_id"][ix].astype(str).tolist()
        denominator=z["episode_control_cost"][ix]
    learned=previous("reconstructed_state_normalized_none_h8");truth=previous("true_state_normalized_none_h8")
    draw=np.random.default_rng(2026120343).integers(0,128,(10000,128))
    def pp(x):
        x=np.asarray(x);boots=100*x[draw].mean(axis=1)
        return {"pp":float(100*x.mean()/denominator.mean()),"ci95":np.quantile(boots/denominator.mean(),[.025,.975]).tolist(),
                "ci95_joint_B0":np.quantile(boots/denominator[draw].mean(1),[.025,.975]).tolist()}
    stats={k:pp(np.asarray(v)-denominator) for k,v in vals.items()}
    stats["deployed_B0"]=pp(base-denominator)
    fullgap=pp(learned-truth);closed=pp(learned-np.array(vals["truncated"]))
    stats["learned_minus_true"]=fullgap;stats["learned_minus_filter"]=closed
    stats["learned_minus_filter_with_continuation"]=pp(previous("reconstructed_state_normalized_tail_h8")-vals["continuation"])
    stats["filter_minus_true_with_continuation"]=pp(np.asarray(vals["continuation"])-previous("true_state_normalized_tail_h8"))
    stats["gap_point_and_interval_conditions"]=closed["pp"]>=.5*fullgap["pp"] and closed["ci95"][0]>0.
    stats["noiseless_check_file"]=sha(a.run/"results/estimators/heat_noiseless.json")
    (output/"summary.json").write_text(json.dumps({"unit":"128 development scenarios","score":"normalized, K10, H8",
        "notes":"Identical deployed B0 entry for reference search across observers. Full-state reconstructed input only for the B0-KF comparator.",
        "selection_and_source":sources,"stats":stats},indent=2),encoding="utf-8")
    print(json.dumps(stats))


if __name__=="__main__":
    main()
