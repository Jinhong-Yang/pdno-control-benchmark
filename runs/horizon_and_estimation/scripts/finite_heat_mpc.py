"""Condensed finite-horizon heat MPC and the common unprojected feedback terminal."""
import numpy as np
import osqp
from scipy import sparse
from scipy.fft import dst,idst


class FiniteTerminal:
    """Quadratic value of the schedule-aware, unprojected B0 recursion, without its bound penalty."""
    def __init__(self,plant,goals):
        self.plant=plant;self.goals=np.asarray(goals);self.ticks,n=self.goals.shape;self.n=n
        x=plant.x
        rates=4*plant.kappa*(n+1)**2*np.sin(.5*np.pi*x)**2+plant.decay
        self.d=(1-.01*rates)/(1+.01*rates)
        self.g=(.02*dst(plant.basis,type=1,norm="ortho")/(1+.01*rates)).T
        self.goals_modal=dst(self.goals,type=1,norm="ortho",axis=1)
        self.P=np.zeros((self.ticks+1,n+2,n+2));self.linear=np.zeros((self.ticks+1,n+2));self.constant=np.zeros(self.ticks+1)
        feedback=dst(plant.feedback,type=1,norm="ortho",axis=1)
        U=np.column_stack([-feedback,np.zeros((2,2))]);E=np.vstack([self.g,np.eye(2)])
        d=np.r_[self.d,0.,0.];W=np.r_[np.full(n,1/n),.06,.06];diag=np.diag_indices(n+2)
        cache={};self.intercepts=[]
        for goal in self.goals:
            key=goal.tobytes()
            if key not in cache:
                cache[key]=plant.goal_terms(goal)[0]
            self.intercepts.append(cache[key])
        for t in range(self.ticks-1,-1,-1):
            c=self.intercepts[t];f=E@c
            Q=self.P[t+1].copy();Q[diag]+=W
            Y=Q@E
            pair=(d[:,None]*Y)@U
            P=(d[:,None]*Q)*d+pair+pair.T+U.T@(E.T@Y)@U
            P[-2:,:]-=.05*U;P[:,-2:]-=.05*U.T;P[-2:,-2:]+=.05*np.eye(2)
            self.P[t]=.5*(P+P.T)
            ell=self.linear[t+1].copy();ell[:n]-=self.goals_modal[t]/n
            qq=Q@f+ell
            self.linear[t]=d*qq+U.T@(E.T@qq);self.linear[t,-2:]-=.05*c
            self.constant[t]=self.constant[t+1]+f@(Q@f)+2*ell@f+self.goals_modal[t]@self.goals_modal[t]/n

    def value(self,t,q,prev):
        z=np.r_[dst(q,type=1,norm="ortho"),prev]
        return float(z@self.P[t]@z+2*self.linear[t]@z+self.constant[t])

    def validation(self,initial):
        result=[]
        for t in sorted(set([0,self.ticks//2,max(self.ticks-5,0),self.ticks])):
            q=np.asarray(initial,dtype=float).copy();prev=np.array([.2,.75])
            expected=self.value(t,q,prev);direct=0.
            for j in range(t,self.ticks):
                u=self.intercepts[j]-self.plant.feedback@q
                q=self.plant.scipy_step(q,u)
                direct+=np.mean((q-self.goals[j])**2)+.01*(u@u)+.05*np.sum((u-prev)**2)
                prev=u
            error=abs(expected-direct)/max(1.,abs(direct))
            if error>1.e-9:
                raise ValueError(("Unprojected terminal mismatch",t,expected,direct,error))
            result.append(error)
        return max(result)


class CondensedPlan:
    def __init__(self,terminal,h,blocks):
        self.term=terminal;self.h=h;self.n=terminal.n;self.blocks=min(h,blocks)
        n=self.n;b=self.blocks;nv=2*b
        self.indices=np.arange(h)*b//h
        self.command=np.eye(nv).reshape(b,2,nv)[self.indices]
        self.change=self.command.copy();self.change[1:]-=self.command[:-1]
        self.powers=terminal.d**np.arange(1,h+1)[:,None]
        self.fields=np.empty((h,n,nv))
        current=np.zeros((n,nv))
        for j in range(h):
            current=terminal.d[:,None]*current+terminal.g@self.command[j]
            self.fields[j]=current
        self.spatial=idst(self.fields,type=1,norm="ortho",axis=1)
        X=self.fields.reshape(-1,nv);B=self.command.reshape(-1,nv);D=self.change.reshape(-1,nv)
        self.H=2*(X.T@X/n+.01*(B.T@B)+.05*(D.T@D))
        self.end=np.vstack([self.fields[-1],self.command[-1]])
        Ib=np.eye(nv);delta=Ib.copy();delta[2:]-=Ib[:-2]
        self.constraints=sparse.csc_matrix(np.vstack([Ib,delta]))
        self.cache={}

    def objective(self,t,state,previous):
        T=self.term;n=self.n
        free=self.powers*dst(state,type=1,norm="ortho")
        end=np.r_[free[-1],0.,0.];key=t+self.h
        if key not in self.cache:
            product=self.end.T@T.P[key]
            self.cache[key]=(self.H+2*product@self.end,product,2*self.end.T@T.linear[key])
        H,product,lin=self.cache[key]
        g=(2/n)*np.einsum("tnv,tn->v",self.fields,free-T.goals_modal[t:key],optimize=False)
        g+=2*product@end+lin-.1*self.change[0].T@previous
        return H,g,idst(free,type=1,norm="ortho",axis=1)

    def bounds(self,previous):
        count=self.blocks*2
        pre=np.zeros(count);pre[:2]=previous
        return np.r_[np.zeros(count),pre-.1],np.r_[np.ones(count),pre+.1]

    def penalty(self,u,free,derivatives=False):
        field=free+np.einsum("tnv,v->tn",self.spatial,u,optimize=False)
        pos=np.maximum(field-self.term.plant.bound,0);neg=np.minimum(field,0)
        residual=pos+neg;val=10*np.sum(residual**2)/self.n
        if not derivatives:
            return val
        active=residual!=0
        if not np.any(active):
            return val,np.zeros_like(u),None
        X=self.spatial[active]
        return val,(20/self.n)*(X.T@residual[active]),(20/self.n)*(X.T@X)

    def grid(self,t,state,prev,commands):
        if self.blocks!=1:
            raise ValueError("A held command is a one-block plan")
        H,g,free=self.objective(t,state,prev)
        cost=.5*np.einsum("ki,ij,kj->k",commands,H,commands)+commands@g
        for j,u in enumerate(commands):
            cost[j]+=self.penalty(u,free)
        best=int(cost.argmin())
        return commands[best],best

    def kkt(self,u,dual,H,g,free,low,high):
        A=self.constraints;z=A@u
        _,dg,_=self.penalty(u,free,True);grad=H@u+g+dg;at=A.T@dual
        residual=np.max(abs(grad+at))/max(1.,np.max(abs(grad)),np.max(abs(at)))
        primal=max(0.,np.max(z-high),np.max(low-z))
        comp=np.max(abs(np.maximum(dual,0)*(high-z)+np.minimum(dual,0)*(z-low)))/max(1.,np.max(abs(dual)))
        return float(max(residual,primal,comp))

    def solve(self,t,state,prev):
        H,g,free=self.objective(t,state,prev);lo,hi=self.bounds(prev);u=np.tile(prev,self.blocks)
        for it in range(24):
            pen,dg,dd=self.penalty(u,free,True)
            hessian=H if dd is None else H+dd
            linear=g if dd is None else g+dg-dd@u
            solver=osqp.OSQP()
            solver.setup(P=sparse.triu(hessian,format="csc"),q=linear,A=self.constraints,l=lo,u=hi,
                eps_abs=1.e-9,eps_rel=1.e-9,polishing=True,max_iter=30000,verbose=False)
            solver.warm_start(x=u);answer=solver.solve()
            if answer.info.status_val not in (1,2):
                raise ValueError(("Horizon QP did not converge",t,self.h,self.blocks,answer.info.status))
            cand=answer.x;dual=answer.y
            err=self.kkt(cand,dual,H,g,free,lo,hi)
            if err<=5.e-7:
                return cand[:2].copy(),err,it+1
            direction=cand-u;old=.5*u@H@u+g@u+pen;slope=(H@u+g+dg)@direction
            for j in range(24):
                du=2.**(-j);trial=u+du*direction
                if .5*trial@H@trial+g@trial+self.penalty(trial,free)<=old+1.e-4*du*slope+2.e-12:
                    u=trial
                    break
            else:
                raise ValueError(("Hinge-cost line search failed",t,err))
        raise ValueError(("Horizon QP did not meet KKT tolerance",t,err))
