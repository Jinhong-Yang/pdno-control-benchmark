"""Vectorized NumPy scorer preserving factorial's component reduction arithmetic."""
import numpy as np

def batch_score(forecast,goal,actions,previous,qmax,pde,mode):
 f=np.asarray(forecast,np.float32);g=np.asarray(goal,np.float32)
 a=np.asarray(actions,np.float32);p=np.asarray(previous,np.float32)
 assert f.ndim==4 and g.shape==(f.shape[0],f.shape[-1])
 tracking=np.mean((f-g[:,None,None,:])**2,axis=(-2,-1)).astype(np.float64)
 effort=.01*np.sum(a*a,axis=-1).astype(np.float64)
 slew=.05*np.sum((a-p[:,None,:])**2,axis=-1).astype(np.float64)/(f.shape[-2] if mode=='aligned' else 1)
 v=np.maximum(abs(f)-np.float32(qmax),0)**2 if pde=='burgers' else np.maximum(-f,0)**2+np.maximum(f-np.float32(qmax),0)**2
 return tracking+effort+slew+10*np.mean(v,axis=(-2,-1)).astype(np.float64)
