"""Vectorized CPU implementation of the archived Burgers forecast arithmetic (FP64 between horizon endpoints)."""
import numpy as np
from pdno.data.generate import _periodic_actuators

class BurgersCPU:
 def __init__(self,nu,n=256,substeps=80):
  self.n=int(n);self.substeps=int(substeps);self.dt=.02/substeps
  k=2*np.pi*np.fft.fftfreq(n,d=1/n);mode=np.fft.fftfreq(n)*n
  self.dk=1j*k;self.dk[abs(mode)>n/3]=0
  self.mul=np.exp(-np.asarray(nu,dtype=np.float64)[:,None]*k*k*self.dt/2)
  self.basis=_periodic_actuators(n)
 def advance(self,initial,actions,extra_force=None):
  q=np.asarray(initial,dtype=np.float64).copy();f=np.asarray(actions,dtype=np.float64)@self.basis
  if extra_force is not None:f=f+extra_force
  def rhs(x):return -np.fft.ifft(self.dk*np.fft.fft(.5*x*x,axis=-1),axis=-1).real+f
  for _ in range(self.substeps):
   q=np.fft.ifft(self.mul*np.fft.fft(q,axis=-1),axis=-1).real
   k1=rhs(q);k2=rhs(q+.5*self.dt*k1);k3=rhs(q+.5*self.dt*k2);k4=rhs(q+self.dt*k3)
   q=q+self.dt/6*(k1+2*k2+2*k3+k4)
   q=np.fft.ifft(self.mul*np.fft.fft(q,axis=-1),axis=-1).real
  return q
