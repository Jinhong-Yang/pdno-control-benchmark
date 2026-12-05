"""Forced reaction–diffusion reference and local modal feedback."""
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.linalg import eigh_tridiagonal, expm, solve_banded, solve_discrete_are

from heat_rollout import advance, base_action, field_cost


def shapes(n):
    x=np.arange(1,n+1,dtype=float)/(n+1)
    return x,np.stack([np.exp(-.5*((x-c)/.1)**2) for c in (.3,.7)])


def steady(kappa,mu,command,n=256):
    _,basis=shapes(n)
    forcing=command@basis
    stencil=kappa*(n+1)**2
    q=np.zeros(n)
    # Implicit pseudo-time continuation from zero selects the positive branch.
    # Newton within each step solves the full nonlinear discrete equation.
    for delta in (.25,.5,1.,2.,4.,8.,16.,64.,np.inf):
        old=q.copy()
        inv=0. if np.isinf(delta) else 1./delta
        for _ in range(30):
            res=(2*stencil-mu)*q+q**3-forcing+inv*(q-old)
            res[1:]-=stencil*q[:-1];res[:-1]-=stencil*q[1:]
            if np.max(np.abs(res))<2e-10:
                break
            ab=np.zeros((3,n));ab[1]=2*stencil-mu+3*q*q+inv;ab[0,1:]=ab[2,:-1]=-stencil
            update=solve_banded((1,1),ab,res,check_finite=False)
            q-=update
        else:
            raise ArithmeticError("Steady reference failed to converge")
    rate=eigh_tridiagonal(2*stencil-mu+3*q*q,np.full(n-1,-stencil),eigvals_only=True,
                          select="i",select_range=(0,0),check_finite=False)[0]
    return q,float(rate),float(np.max(np.abs(res)))


class ReactionPlant:
    def __init__(self,kappa,mu,command,goal,substeps=4):
        self.kappa,self.mu,self.goal=kappa,mu,goal
        n=len(goal);self.n=n
        x,basis=shapes(n)
        self.x=x
        self.substeps=substeps;dt=.02/substeps
        self.r=kappa*dt*(n+1)**2/2.
        self.inverse=np.empty(n);self.inverse[0]=1./(1+2*self.r)
        for j in range(1,n):
            self.inverse[j]=1./(1+2*self.r-self.r**2*self.inverse[j-1])
        self.force=np.ascontiguousarray(dt*basis)
        self.exp_half=np.exp(mu*dt/2)
        self.logistic=np.expm1(mu*dt)/mu
        self.bound=2.1322593092918396
        self.modes=np.sin(np.pi*x[:,None]*np.arange(1,8))
        norm=(n+1)/2
        diffusion=-4*kappa*(n+1)**2*np.sin(np.pi*np.arange(1,8)/(2*(n+1)))**2
        lin=np.diag(diffusion)+self.modes.T@((mu-3*goal**2)[:,None]*self.modes)/norm
        inj=self.modes.T@basis.T/norm
        disc=expm(lin*.02)
        control=np.linalg.solve(lin,(disc-np.eye(7))@inj)
        p=solve_discrete_are(disc,control,np.eye(7),.1*np.eye(2))
        self.gain=np.linalg.solve(.1*np.eye(2)+control.T@p@control,control.T@p@disc)
        projection=np.linalg.solve(self.modes.T@self.modes+1e-3*np.eye(7),self.modes.T)
        self.feedback=np.ascontiguousarray(self.gain@projection)
        self.intercept=command+self.gain@np.linalg.lstsq(self.modes,goal,rcond=None)[0]


@njit(cache=True,nogil=True)
def advance_reaction(q,u,r,inverse,force,nsub,factor,logistic):
    # Exact reaction half-step and affine Dirichlet CN diffusion/source step.
    a=q.copy();b=np.empty_like(q)
    for i in range(nsub):
        for j in range(a.size):
            a[j]=factor*a[j]/np.sqrt(1.+logistic*a[j]*a[j])
        advance(a,b,u,r,0.,inverse,force)
        for j in range(a.size):
            a[j]=factor*b[j]/np.sqrt(1.+logistic*b[j]*b[j])
    return a


@njit(cache=True,nogil=True)
def scores(q,previous,commands,holds,horizon,remaining,tail,extra,goal,intercept,feedback,
           bound,r,inv,force,nsub,factor,logistic):
    end=remaining if tail else horizon
    v=np.empty(len(holds));first=np.empty_like(commands)
    for i in range(len(holds)):
        duplicate=-1
        for k in range(i):
            if holds[k]==holds[i] and (holds[i]==0 or (commands[k,0]==commands[i,0] and commands[k,1]==commands[i,1])):
                duplicate=k
                break
        if duplicate>=0:
            v[i]=v[duplicate];first[i]=first[duplicate]
            continue
        state=q.copy();last=previous.copy();cost=0.
        for j in range(end):
            u=commands[i] if j<holds[i] else base_action(state,last,intercept,feedback)
            if j==0:
                first[i]=u
            state=advance_reaction(state,u,r,inv,force,nsub,factor,logistic)
            track,viol=field_cost(state,goal,bound)
            slew=(u[0]-last[0])**2+(u[1]-last[1])**2
            cost+=track+viol+.01*(u[0]*u[0]+u[1]*u[1])+.05*slew
            if j==0:
                cost+=extra*slew
            last=u
        v[i]=cost
    return v,first


def initial_field(weights,amplitude,n):
    def shape(size):
        x=shapes(size)[0]
        return np.sin(np.pi*x)*(.2+(np.sin(np.pi*x[:,None]*np.arange(1,9))@weights)**2)
    return shape(n)*amplitude/shape(256).max()
