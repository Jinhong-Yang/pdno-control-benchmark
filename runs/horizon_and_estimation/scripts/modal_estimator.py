"""Fixed-lag sensor-only modal filters for the two benchmark plants."""
from functools import lru_cache

import numpy as np
from scipy.linalg import solve


@lru_cache(maxsize=8)
def geometry(plant,order):
    n=256
    if plant=="heat":
        grid=np.arange(1,n+1)/(n+1)
        wave=np.arange(1,order+1)*np.pi
        basis=np.sin(grid[:,None]*wave)
        sensor=basis[np.arange(16)*17]
        force=np.stack([np.exp(-.5*((grid-x)/.1)**2) for x in (.3,.7)]).T
        return basis,sensor,2/(n+1)*basis.T@force,wave,None
    grid=np.arange(n)/n
    basis=[np.ones(n)];derivative=[np.zeros(n)];wave=[0.]
    for k in range(1,order+1):
        w=2*np.pi*k
        si=np.sin(w*grid);co=np.cos(w*grid)
        basis.extend((si,co));derivative.extend((w*co,-w*si));wave.extend((w,w))
    basis=np.stack(basis,axis=-1);derivative=np.stack(derivative,axis=-1)
    scale=np.r_[1.,np.full(2*order,2.)]/n
    force=[]
    for x in (.25,.75):
        d=np.minimum(abs(grid-x),1-abs(grid-x))
        f=np.exp(-.5*(d/.08)**2);f-=f.mean();force.append(f/abs(f).max())
    nonlinear=.5*np.einsum("xi,xj,xk->ijk",derivative*scale,basis,basis,optimize=True)
    # All aliases below the Galerkin quadrature precision are numerical zeros.
    nonlinear[np.abs(nonlinear)<1e-12]=0.
    return basis,basis[::16],(basis.T@np.stack(force).T)*scale[:,None],np.array(wave),nonlinear


class ModalDynamics:
    def __init__(self,plant,material,order):
        self.plant=plant
        self.basis,self.sensor,self.force,wave,self.tensor=geometry(plant,order)
        self.dim=len(wave);self.eye=np.eye(self.dim)
        if plant=="heat":
            rate=material[0]*wave**2+material[1]
            self.decay=np.exp(-.02*rate);self.input=(-np.expm1(-.02*rate)/rate)[:,None]*self.force
            self.jac=np.diag(self.decay)
        else:
            self.substeps=4;self.dt=.02/self.substeps
            self.decay=np.exp(-.5*self.dt*material[0]*wave**2)
            self.tensor_flat=self.tensor.reshape(self.dim*self.dim,self.dim)
        self.rank=int(np.linalg.matrix_rank(self.sensor,tol=1e-9))

    def step(self,z,action):
        if self.plant=="heat":
            return self.decay*z+self.input@action,self.jac
        a=self.force@action;J=self.eye.copy();dt=self.dt
        for _ in range(self.substeps):
            z=self.decay*z
            mz=(self.tensor_flat@z).reshape(self.dim,self.dim)
            mid=z+.5*dt*(mz@z+a)
            mm=(self.tensor_flat@mid).reshape(self.dim,self.dim)
            jac=self.eye+dt*(2*mm)@(self.eye+dt*mz)
            z=self.decay*(z+dt*(mm@mid+a))
            J=(self.decay[:,None]*jac*self.decay[None,:])@J
        return z,J


class FixedLagFilter:
    def __init__(self,dynamics,process_variance,measurement_variance=.01**2,lag=8):
        self.model=dynamics; self.r=measurement_variance;self.q=process_variance;self.lag=lag
        self.measured={};self.posterior={};self.actions={};self.latest=-1
        self.start_x=np.zeros(dynamics.dim);self.start_P=.25*np.eye(dynamics.dim)

    def update(self,t,values,capture,mask,last_action):
        if t!=self.latest+1:
            raise ValueError("Observations must be supplied in decision order")
        self.latest=t
        if t>0:
            self.actions[t-1]=np.asarray(last_action,float).copy()
        earliest=t
        for sensor in np.flatnonzero(mask):
            stamp=int(capture[sensor])
            if stamp>t:
                raise ValueError("A future observation was supplied")
            if stamp<max(0,t-self.lag):
                continue
            record=self.measured.setdefault(stamp,{})
            value=float(values[sensor])
            if sensor not in record:
                record[sensor]=value;earliest=min(earliest,stamp)
            elif record[sensor]!=value:
                raise ValueError("An already delivered sensor reading changed")
        for k in range(earliest,t+1):
            if k==0:
                x=self.start_x.copy();P=self.start_P.copy()
            else:
                old,cov=self.posterior[k-1]
                x,F=self.model.step(old,self.actions[k-1])
                P=F@cov@F.T+self.q*self.model.eye
            record=self.measured.get(k,{})
            if record:
                idx=sorted(record);C=self.model.sensor[idx];y=np.array([record[s] for s in idx])
                S=C@P@C.T+self.r*np.eye(len(idx))
                K=solve(S,C@P,assume_a="pos",check_finite=False).T
                x=x+K@(y-C@x)
                M=self.model.eye-K@C
                P=M@P@M.T+self.r*(K@K.T)
            self.posterior[k]=x,(P+P.T)*.5
        # Keep a posterior anchor just before the oldest replayable tick.
        expired=t-self.lag-2
        for buffer in (self.measured,self.posterior,self.actions):
            buffer.pop(expired,None)
        return self.model.basis@self.posterior[t][0]


def replay(data,i,plant,order,variance,noiseless=False):
    coeff=[float(data["nu"][i])] if plant=="burgers" else [float(data["kappa"][i]),float(data["decay"][i])]
    m=ModalDynamics(plant,coeff,order)
    filt=FixedLagFilter(m,variance)
    truth=data["state_true"][i]
    truncated=(m.basis@np.linalg.lstsq(m.basis,truth.T,rcond=None)[0]).T
    err=[];floor=[];den=[];hits=[]
    for t,q in enumerate(truth):
        if noiseless:
            y=q[::16] if plant=="burgers" else q[np.arange(16)*17]
            cap=np.full(16,t);mask=np.ones(16,bool)
        else:
            y=data["sensor_value"][i,t];cap=data["sensor_capture_time"][i,t];mask=data["sensor_mask"][i,t]
            if np.any(data["sensor_receive_time"][i,t][mask]>t):
                raise ValueError("Stored observation was received after the decision")
        a=data["action_applied"][i,t-1] if t else np.zeros(2)
        estimate=filt.update(t,y,cap,mask,a)
        e=np.linalg.norm(estimate-q);best=np.linalg.norm(truncated[t]-q)
        hits.append(e<=1.1*best)
        err.append(e*e);floor.append(best*best);den.append(np.dot(q.astype(float),q.astype(float)))
    return [sum(err),sum(floor),sum(den),int(np.any(hits)),next((j for j,h in enumerate(hits) if h),-1),
            int(hits[-1]),np.sqrt(err[-1])/max(np.sqrt(floor[-1]),1e-14),m.rank,m.dim]
