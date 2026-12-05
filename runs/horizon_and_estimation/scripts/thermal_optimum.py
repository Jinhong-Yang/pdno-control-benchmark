"""Input-constrained offline heat control with primal and convex lower bounds."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import osqp
from scipy import sparse
from scipy.fft import dst, idst
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from run_heat import sha


class CondensedHeat:
    def __init__(self,kappa,decay,initial,goal,bound,steps=200):
        self.n=len(initial);self.steps=steps;self.bound=bound
        self.initial=np.asarray(initial,float)
        self.goal=np.broadcast_to(np.asarray(goal,float),(steps,self.n))
        x=np.arange(1,self.n+1)/(self.n+1)
        basis=np.stack([np.exp(-.5*((x-m)/.1)**2) for m in (.3,.7)])
        rates=4*kappa*(self.n+1)**2*np.sin(.5*np.pi*x)**2+decay
        self.d=(1-.01*rates)/(1+.01*rates)
        self.g=(.02*dst(basis,type=1,norm="ortho")/(1+.01*rates)).T
        self.init_coeff=dst(self.initial,type=1,norm="ortho")
        self.powers=self.d[None,:]**np.arange(steps)[:,None]
        self.free=idst(self.powers*self.d*self.init_coeff,type=1,norm="ortho",axis=1)
        self.impulse=idst(self.powers[:,None,:]*self.g.T[None,:,:],type=1,norm="ortho",axis=-1)
        dtime=sparse.diags([np.ones(steps),-np.ones(steps-1)],[0,-1],format="csc")
        self.D=sparse.kron(dtime,sparse.eye(2),format="csc")
        self.previous=np.zeros(2*steps);self.previous[:2]=.4
        self.constraints=sparse.vstack([sparse.eye(2*steps),self.D],format="csc")
        self.low=np.r_[np.zeros(2*steps),self.previous-.1]
        self.high=np.r_[np.ones(2*steps),self.previous+.1]
        self.lp_A=sparse.vstack([self.D,-self.D],format="csr")
        self.lp_b=np.r_[self.previous+.1,.1-self.previous]

    def fields(self,action):
        cur=self.init_coeff.copy();hist=np.empty((self.steps,self.n))
        for j,u in enumerate(action.reshape(-1,2)):
            cur=self.d*cur+self.g@u
            hist[j]=cur
        return idst(hist,type=1,norm="ortho",axis=1)

    def cost(self,a,q):
        exc=np.maximum(q-self.bound,0)+np.minimum(q,0)
        return (np.sum((q-self.goal)**2)/self.n+.01*np.dot(a,a)+
                .05*np.sum((self.D@a-self.previous)**2)+10*np.sum(exc*exc)/self.n)

    def base_quadratic(self):
        n,t=self.n,self.steps
        gram=np.zeros((t,2,t,2))
        products=(self.g[:,:,None]*self.g[:,None,:]).reshape(n,4)
        geos=np.cumsum(self.powers**2,axis=0)
        for j in range(t):
            matrix=self.powers[:j+1]@(products*(geos[t-1-j]/n)[:,None])
            block=matrix[::-1].reshape(j+1,2,2)
            gram[:j+1,:,j,:]=block
            gram[j,:,:j,:]=block[:-1].transpose(2,0,1)
        h=2*(gram.reshape(2*t,2*t)+.01*np.eye(2*t)+.05*(self.D.T@self.D).toarray())
        error=dst(self.free-self.goal,type=1,norm="ortho",axis=1)
        adj=np.zeros(n);g=np.empty((t,2))
        for j in range(t-1,-1,-1):
            adj=error[j]+self.d*adj
            g[j]=2*(self.g.T@adj)/n
        return h,g.ravel()-.10*(self.D.T@self.previous)

    def rows(self,times,locations):
        matrix=np.zeros((len(times),self.steps,2))
        for i,(t,x) in enumerate(zip(times,locations)):
            matrix[i,:t+1]=self.impulse[t::-1,:,x]
        return matrix.reshape(len(times),self.steps*2)

    def feasibility(self):
        # Solve the minimax LP by constraint generation. A feasible full-grid
        # witness at a zero relaxation lower bound proves global optimality.
        t=self.steps;nv=2*t
        rates=sparse.hstack([self.lp_A,sparse.csr_matrix((2*nv,1))],format="csr")
        physical=[];limits=[];inv=np.r_[np.zeros(nv),1.]
        ramp=np.repeat(np.maximum(.4-.1*np.arange(1,t+1),0.),2)
        for j in range(100):
            A=sparse.vstack([rates,sparse.csr_matrix(np.array(physical).reshape(-1,nv+1))],format="csr")
            res=linprog(inv,A_ub=A,b_ub=np.r_[self.lp_b,limits],bounds=[(0.,1.)]*nv+[(0.,None)],method="highs")
            if not res.success:
                raise ValueError(res.message)
            a=ramp if j==0 else res.x[:-1]
            q=self.fields(a)
            # Include the lower heat bound as well as the upper bound.
            exceed=np.maximum(q-self.bound,-q)
            tick,loc=np.unravel_index(np.argmax(exceed),q.shape)
            maximum=max(float(exceed[tick,loc]),0.)
            if maximum<=res.fun+1e-9:
                return a,float(res.fun),maximum,j+1
            high=q[tick,loc]>=self.bound
            sign=1. if high else -1.
            physical.append(np.r_[sign*self.rows([tick],[loc])[0],-1.])
            limits.append((self.bound if high else 0.)-sign*self.free[tick,loc])
        raise ValueError("LP constraint generation did not converge")

    def feasible(self,x):
        u=x.reshape(-1,2).copy()
        last=np.full(2,.4)
        for j in range(len(u)):
            u[j]=np.clip(u[j],np.maximum(0.,last-.1),np.minimum(1.,last+.1))
            last=u[j]
        return u.ravel()

    def optimum(self):
        h0,g0=self.base_quadratic()
        a=np.full(2*self.steps,.4)
        for j in range(32):
            q=self.fields(a);cost=self.cost(a,q)
            ticks,loc=np.where((q>self.bound)|(q<0))
            A=self.rows(ticks,loc)
            target=np.where(q[ticks,loc]>self.bound,self.bound,0.0)
            scale=20./self.n
            h=h0+scale*(A.T@A)
            g=g0+scale*(A.T@(self.free[ticks,loc]-target))
            gradient=h@a+g
            lp=linprog(gradient,A_ub=self.lp_A,b_ub=self.lp_b,bounds=(0.,1.),method="highs")
            if not lp.success:
                raise ValueError(lp.message)
            gap=max(0.,float(gradient@a-lp.fun))
            if gap<=max(2e-8,abs(cost)*5e-9):
                return a,q,float(cost),gap,j+1
            solver=osqp.OSQP()
            solver.setup(P=sparse.triu(h,format="csc"),q=g,A=self.constraints,l=self.low,u=self.high,
                         verbose=False,polishing=True,eps_abs=1.e-9,eps_rel=1.e-9,max_iter=20000)
            qp=solver.solve()
            if qp.info.status_val not in (1,2):
                raise ValueError(qp.info.status)
            step=self.feasible(qp.x)-a
            for m in range(24):
                trial=self.feasible(a+2.**(-m)*step)
                if self.cost(trial,self.fields(trial))<=cost+1e-4*gradient@(trial-a)+2e-12:
                    a=trial
                    break
            else:
                raise ValueError(("QP line search",j,gap))
        raise ValueError("QP iteration limit")

    def checked(self):
        feasible,lo,hi,lp_steps=self.feasibility()
        optimum,q,cost,gap,qp_steps=self.optimum()
        # J(v) >= J(u)+grad J(u)(v-u)+0.01*||v-u||^2 for the optimum-related
        # radius, by strong convexity at the constrained minimizer.
        sensitivity=np.sqrt(np.cumsum(np.sum(self.impulse**2,axis=1),axis=0))
        radius=np.sqrt(gap/.01)
        violation=np.maximum(q-self.bound,-q)
        return {"lp_bounds":[lo,hi],"lp_iterations":lp_steps,"qp_iterations":qp_steps,
                "qp_cost":cost,"valid_cost_lower_bound":float(cost-gap),"certified_gap":gap,
                "max_exceedance":float(max(0.,violation.max())),
                "optimal_event_certified":bool(np.max(violation-radius*sensitivity)>1e-7),
                "optimal_no_event_certified":bool(np.max(violation+radius*sensitivity)<=1e-7),
                "feasible_witness":feasible.reshape(-1,2),"optimal_sequence":optimum.reshape(-1,2)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("population",type=Path)
    ap.add_argument("config",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--limit",type=int,default=128)
    ap.add_argument("--workers",type=int,default=2)
    a=ap.parse_args()
    start=time.perf_counter()
    with np.load(a.population,allow_pickle=False) as z:
        data={k:z[k] for k in ("parent_id","state_true","goal","kappa","decay")}
    spec=json.loads(a.config.read_text())["spec"]
    if spec["n"]!=len(data["parent_id"]) or spec["ticks"]!=200:
        raise ValueError("Population does not match the archived episode specification")
    bound=spec["bound"]
    a.output.mkdir(parents=True,exist_ok=True)
    source_sha=sha(Path(__file__));pop_sha=sha(a.population);cfg_sha=sha(a.config)
    def one(i):
        path=a.output/f"parent_{i:03}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                assert str(z["code_sha256"])==source_sha and str(z["population_sha256"])==pop_sha and str(z["config_sha256"])==cfg_sha
                return {k:z[k].item() for k in ("qp_cost","valid_cost_lower_bound","certified_gap","max_exceedance","optimal_event_certified","optimal_no_event_certified","seconds")},z["lp_bounds"].tolist()
        began=time.perf_counter()
        plant=CondensedHeat(data["kappa"][i].item(),data["decay"][i].item(),data["state_true"][i,0],data["goal"][i],bound)
        row=plant.checked()
        row.update(parent_id=data["parent_id"][i],code_sha256=source_sha,population_sha256=pop_sha,
                   config_sha256=cfg_sha,seconds=time.perf_counter()-began)
        temp=path.with_suffix(".partial.npz");np.savez_compressed(temp,**row);os.replace(temp,path)
        return {k:row[k] for k in ("qp_cost","valid_cost_lower_bound","certified_gap","max_exceedance","optimal_event_certified","optimal_no_event_certified","seconds")},row["lp_bounds"]
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(one,range(a.limit)))
    high=max(r[1][1] for r in rows)
    summary={"parents":len(rows),"bound":bound,"lp_max_upper_bound":high,
             "lp_zero":sum(max(abs(v) for v in r[1])<=1e-9 for r in rows),
             "qp_max_certified_gap":max(r[0]["certified_gap"] for r in rows),
             "qp_event_at_returned_solution":sum(r[0]["max_exceedance"]>1e-7 for r in rows),
             "certified_events_at_exact_optimum":sum(r[0]["optimal_event_certified"] for r in rows),
             "certified_no_events_at_exact_optimum":sum(r[0]["optimal_no_event_certified"] for r in rows),
             "mean_episode_cost":np.mean([r[0]["qp_cost"] for r in rows]).item(),"seconds":time.perf_counter()-start,
             "code_sha256":source_sha,"population_sha256":pop_sha,"config_sha256":cfg_sha}
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
