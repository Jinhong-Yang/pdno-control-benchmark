"""Regression checks for fixed-margin inference, population balance and aligned policy endpoints."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp
from threadpoolctl import threadpool_limits

RUN=Path(__file__).resolve().parents[1]
ARCH=RUN.parent/"controlled_evaluation"
sys.path[:0]=[str(RUN/"scripts"),str(ARCH/"scripts")]

from confirmation_design import NAMES,STRATA,STEADY_NI,policies
from generate_confirmation_inputs import records
from paired_costs import holm,paired


def test_one_sided_margin_and_holm():
    b=np.array([8.,9.,12.,11.,10.,7.,13.,10.])
    d=np.array([-.3,.1,.03,.12,-.25,.01,.3,.19])
    draw=np.random.default_rng(911).integers(0,8,(10000,8))
    x=paired(b+d,b,b,draw,"less",3)
    ref=ttest_1samp(100*d/b.mean(),3,alternative="less").pvalue
    assert np.isclose(x["p"],ref) and x["null_boundary_pp"]==3
    y=paired(b+d,b,b,draw,"greater",0)
    assert np.isclose(y["p"],ttest_1samp(100*d/b.mean(),0,alternative="greater").pvalue)
    adj=holm({"a":{"p":.01},"b":{},"c":{"p":.03}})
    assert np.allclose([adj[k]["holm_p"] for k in ("a","b","c")],[.03,1.,.06])


def test_roster_and_balanced_fixture():
    assert len(NAMES)==14
    assert STEADY_NI["alternative"]=="less" and STEADY_NI["margin_pp"]==3
    assert STEADY_NI["stratum"]=="locked_nominal" and STEADY_NI["family"]=="standalone auxiliary"
    assert (STEADY_NI["system"],STEADY_NI["left"],STEADY_NI["right"],"less",3) not in NAMES.values()
    for system in ("burgers","heat"):
        cs=policies(system,"adaptive")
        ids={(v["label"],v.get("seed")) for v in cs}
        assert len(ids)==len(cs)
        groups={v["label"] for v in cs}|{"finite_learned_free_h8","finite_learned_grid_h8","selected_P_normalized_none_k10"}
        assert all(l in groups and r in groups for p,l,r,_,_ in NAMES.values() if system==p)
        if system=="heat":assert {STEADY_NI["left"],STEADY_NI["right"]}<=groups
        for role in STRATA:
            pop=records("non-confirmatory-unit-fixture",system,role,4,set())
            assert len(set(pop["parent_id"]))==4
            if system=="heat":
                assert np.array_equal(pop["goal_step_tick"],[100,-1,100,-1])
                assert np.array_equal(pop["goal"][1::2],pop["goal_step_field"][1::2])
            if role=="locked_coefficient_ood":
                if system=="heat": assert np.all((pop["kappa"]>=.024)&(pop["kappa"]<=.032))
                else: assert np.all(pop["nu"][::2]<.0081) and np.all(pop["nu"][1::2]>.0349)


def test_heat_scoring_and_feedback_on_existing_inputs():
    import evaluation_v2 as e
    from evaluate_confirmation import inputs,raw_group
    p=ARCH/"data/heldout_inputs/heat_locked_delay_dropout.npz"
    with threadpool_limits(limits=1):
        rows,ids=inputs(e,"heat",p,2)
        for kind in ("B0","B0-filter","true","zero"):
            cell=dict(kind=kind,K=10,H=8,scale="normalized",ending="none")
            out=raw_group(e,"heat",rows,np.arange(2),cell,None,1e-10,{})
            assert np.array_equal(out["parent_id"],ids)
            assert np.allclose(out["components"].sum(1),out["episode_cost"])
            assert np.isfinite(out["actions"]).all() and out["actions"].shape==(2,200,2)
            if kind=="zero":assert np.max(np.abs(out["actions"]))==0


def test_heat_learned_tail_at_deployed_and_privileged_endings():
    import json
    import torch
    import evaluation_v2 as e
    from evaluate_confirmation import inputs,raw_group
    rows,ids=inputs(e,"heat",ARCH/"data/heldout_inputs/heat_locked_nominal.npz",2)
    frozen=json.loads((ARCH/"evidence/heldout_policy.json").read_text())
    record=next(item for item in frozen["original_models"]["heat_P"] if item["seed"]==11)
    model=e.load_controller("P","heat",11,ARCH.parents[1]/record["checkpoint"],torch.device("cpu"))
    previous=None
    with threadpool_limits(limits=1):
        for ending in ("none","tail"):
            cell=dict(kind="P",K=10,H=8,scale="normalized",ending=ending)
            out=raw_group(e,"heat",rows,np.arange(len(ids)),cell,model,None,None)
            assert np.array_equal(out["parent_id"],ids)
            assert np.allclose(out["episode_cost"],out["components"].sum(1))
            actions=out["actions"]
            assert np.all((actions>=0)&(actions<=1))
            first=np.full_like(actions[:,:1],.4)
            assert np.max(np.abs(np.diff(np.concatenate((first,actions),axis=1),axis=1)))<=.100001
            if previous is not None:
                assert np.any(np.abs(actions-previous)>1.e-7)
            previous=actions
