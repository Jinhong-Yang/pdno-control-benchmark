"""Affine CN heat reference with explicit grid and temporal resolution."""
from functools import lru_cache
import numpy as np
from scipy.linalg import solve_banded
from pdno.data.generate import _dirichlet_actuators

class HeatCN:
 def __init__(self,kappa,decay,n=256,substeps=1):
  self.kappa=float(kappa);self.decay=float(decay);self.n=int(n);self.substeps=int(substeps);self.dt=.02/substeps;self.r=kappa*self.dt*(n+1)**2/2;self.c=decay*self.dt/2
  self.ab=np.zeros((3,n));self.ab[0,1:]=-self.r;self.ab[1]=1+2*self.r+self.c;self.ab[2,:-1]=-self.r
  self.basis=_dirichlet_actuators(n)
 def step(self,q,force):
  q=np.asarray(q,dtype=np.float64).copy();force=np.asarray(force,dtype=np.float64)
  for _ in range(self.substeps):
   b=(1-2*self.r-self.c)*q;b[...,1:]+=self.r*q[...,:-1];b[...,:-1]+=self.r*q[...,1:];b+=self.dt*force
   q=solve_banded((1,1),self.ab,b.T).T
  return q
 def advance(self,q,actions):return self.step(q,np.asarray(actions,dtype=np.float64)@self.basis)
 @lru_cache(maxsize=20)
 def response(self,H):
  q=np.zeros((2,self.n));rows=[]
  for _ in range(H):q=self.step(q,self.basis);rows.append(q.copy())
  return np.stack(rows,axis=1)
 def forecast(self,q,actions,H):
  free=np.asarray(q,dtype=np.float64).copy();rows=[]
  for _ in range(H):free=self.step(free,np.zeros(self.n));rows.append(free.copy())
  return np.stack(rows)[None]+np.einsum('ka,ahn->khn',np.asarray(actions,dtype=np.float64),self.response(H))

def restrict(values,n=128):
 q=np.asarray(values);old=(np.arange(q.shape[-1])+1)/(q.shape[-1]+1);new=(np.arange(n)+1)/(n+1)
 return np.stack([np.interp(new,old,row) for row in q.reshape(-1,q.shape[-1])]).reshape(*q.shape[:-1],n).astype(np.float32)
