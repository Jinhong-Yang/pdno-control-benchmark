"""Short-horizon reference forecasts and full-episode continuation at 256 points."""
import numpy as np
from numba import njit

from heat_rollout import advance,base_action,field_cost


@njit(cache=True,nogil=True)
def reference(initial,commands,h,r,c,inverse,force):
    out=np.empty((len(commands),h,len(initial)))
    for i,u in enumerate(commands):
        current=initial
        for j in range(h):
            advance(current,out[i,j],u,r,c,inverse,force)
            current=out[i,j]
    return out


@njit(cache=True,nogil=True)
def rate_paths(paths,commands,previous,goal,bound,penalty,extra):
    ans=np.zeros(paths.shape[0])
    active=np.zeros(paths.shape[0],np.bool_)
    h=paths.shape[1]
    for i,u in enumerate(commands):
        v=.01*h*np.dot(u,u)+(.05+extra)*np.sum((u-previous)**2)
        for j in range(h):
            tracking,exceed=field_cost(paths[i,j],goal,bound)
            active[i]|=exceed>0
            v+=tracking+.1*penalty*exceed
        ans[i]=v
    return ans,active


@njit(cache=True,nogil=True)
def continuation(endpoints,commands,steps,goal,intercept,feedback,bound,r,c,inv,force):
    tail=np.zeros(len(commands))
    for i in range(len(commands)):
        q=endpoints[i].copy()
        next_q=np.empty_like(q)
        last=commands[i]
        for _ in range(steps):
            u=base_action(q,last,intercept,feedback)
            advance(q,next_q,u,r,c,inv,force)
            t,e=field_cost(next_q,goal,bound)
            tail[i]+=t+e+.01*np.dot(u,u)+.05*np.sum((u-last)**2)
            q,next_q=next_q,q
            last=u
    return tail
