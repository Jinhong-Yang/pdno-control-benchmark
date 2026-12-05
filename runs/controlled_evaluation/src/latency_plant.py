"""Same Burgers RK4/splitting with per-parent measured input arrival steps."""
import numpy as np
import torch
from candidate_control.solvers import BurgersHorizonCUDA

class BurgersLatencyCUDA(BurgersHorizonCUDA):
 def __init__(self,nu,K=1,n=256):
  assert K==1
  self.delay_steps=torch.zeros((len(nu),1,1),device='cuda',dtype=torch.int64)
  self.old_force=torch.zeros((len(nu),1,n),device='cuda',dtype=torch.float64)
  super().__init__(nu,K,n)
 def rhs(self,q):
  return -torch.fft.ifft(self.dk*torch.fft.fft(.5*q*q,dim=-1),dim=-1).real+self.current_force
 def _outer_step(self):
  q=self.q
  for step in range(80):
   self.current_force=torch.where(self.delay_steps>step,self.old_force,self.force)
   q=torch.fft.ifft(self.mul*torch.fft.fft(q,dim=-1),dim=-1).real
   k1=self.rhs(q);k2=self.rhs(q+.5*self.dt*k1);k3=self.rhs(q+.5*self.dt*k2);k4=self.rhs(q+self.dt*k3)
   q=q+self.dt/6*(k1+2*k2+2*k3+k4)
   q=torch.fft.ifft(self.mul*torch.fft.fft(q,dim=-1),dim=-1).real
  self.q.copy_(q)
 @torch.no_grad()
 def advance_delayed(self,initial,actions,previous,delay_steps,extra_force=None):
  assert np.all((np.asarray(delay_steps)>=0)&(np.asarray(delay_steps)<=80))
  self.q.copy_(torch.as_tensor(initial,device='cuda',dtype=torch.float64)[:,None,:])
  self.force.copy_(torch.as_tensor(actions,device='cuda',dtype=torch.float64)[:,None,:]@self.basis)
  self.old_force.copy_(torch.as_tensor(previous,device='cuda',dtype=torch.float64)[:,None,:]@self.basis)
  if extra_force is not None:
   extra=torch.as_tensor(extra_force,device='cuda',dtype=torch.float64)[:,None,:];self.force.add_(extra);self.old_force.add_(extra)
  self.delay_steps.copy_(torch.as_tensor(delay_steps,device='cuda',dtype=torch.int64)[:,None,None]);self.graph.replay()
  return self.q[:,0].float().cpu().numpy()
