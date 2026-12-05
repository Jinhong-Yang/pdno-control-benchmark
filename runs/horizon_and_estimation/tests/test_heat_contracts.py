from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_banded

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from heat_rollout import HeatPlant, advance, planned_scores, plans
from thermal_optimum import CondensedHeat


def discrete():
    n=24
    x=np.arange(1,n+1)/(n+1)
    q=.26*np.sin(np.pi*x)
    return CondensedHeat(.012,.3,q,.41*np.sin(np.pi*x),.45,steps=9)


def test_condensation_matches_independent_banded_time_stepping():
    p=discrete()
    rng=np.random.default_rng(25)
    a=.4+rng.uniform(-.03,.03,(p.steps,2))
    n=p.n; k=.012;rho=.3;r=.01*k*(n+1)**2
    ab=np.zeros((3,n));ab[1]=1+2*r+.01*rho;ab[0,1:]=ab[2,:-1]=-r
    grid=np.arange(1,n+1)/(n+1)
    basis=np.stack([np.exp(-.5*((grid-x)/.1)**2) for x in (.3,.7)])
    q=p.initial.copy(); states=[]
    for u in a:
        b=(1-2*r-.01*rho)*q+.02*(u@basis);b[1:]+=r*q[:-1];b[:-1]+=r*q[1:]
        q=solve_banded((1,1),ab,b)
        states.append(q.copy())
    fields=p.fields(a.ravel())
    np.testing.assert_allclose(fields,states,rtol=1e-12,atol=1e-14)
    times=np.array([0,3,8]); loc=np.array([7,0,23])
    np.testing.assert_allclose(p.free[times,loc]+p.rows(times,loc)@a.ravel(),fields[times,loc],atol=1e-13)
    h,g=p.base_quadratic()
    np.testing.assert_allclose(h,h.T,atol=2e-15)
    direction=rng.normal(size=a.size);v=a.ravel();eps=1e-6
    f=lambda z:p.cost(z,p.fields(z))
    np.testing.assert_allclose((f(v+eps*direction)-f(v-eps*direction))/(2*eps),(h@v+g)@direction,atol=2e-9)
    best=p.checked()
    assert best["valid_cost_lower_bound"]<=best["qp_cost"]<=f(v)
    assert best["lp_bounds"]==[0.,0.]


def test_tail_score_and_single_decision_slew():
    fake_gain=lambda k,d:(np.zeros((2,7)),np.ones((7,2)),np.ones(7))
    p=HeatPlant(.011,.31,2.13,fake_gain,grid_size=20)
    grid=p.x; initial=.2*np.sin(np.pi*grid); goal=.4*np.sin(np.pi*grid)
    prev=np.full(2,.4); nominal=np.array([.45,.44]); ht=4; remaining=8
    a,holds,names=plans(prev,nominal,ht,True,False,np.array([.35,.35]),2)
    intercept=np.array([.23,.21]); steady=np.zeros(2)
    vals,actions=planned_scores(initial,prev,a,holds,ht,remaining,True,goal,intercept,steady,False,0.,
                                 p.bound,p.r,p.c,p.inverse,p.forcing,p.feedback)
    original,_=planned_scores(initial,prev,a,holds,ht,remaining,True,goal,intercept,steady,False,.05*(ht-1),
                               p.bound,p.r,p.c,p.inverse,p.forcing,p.feedback)
    np.testing.assert_allclose(original-vals,.05*(ht-1)*np.sum((actions-prev)**2,axis=1),atol=3e-15)
    for i,name in enumerate(names):
        q=initial.copy();last=prev.copy();cost=0.
        for t in range(remaining):
            u=a[i] if t<holds[i] else np.clip(intercept,np.maximum(0,last-.1),np.minimum(1,last+.1))
            q=p.scipy_step(q,u)
            cost+=np.mean((q-goal)**2)+.01*np.sum(u*u)+.05*np.sum((u-last)**2)
            last=u
        np.testing.assert_allclose(vals[i],cost,rtol=3e-13)
    assert holds[names.index("remainder")]==2
    assert holds[names.index("feedback")]==0
    # A previously selected remainder expires; it does not reset to H.
    assert plans(prev,nominal,ht,True,False,a[-1],0)[1][-1]==0
