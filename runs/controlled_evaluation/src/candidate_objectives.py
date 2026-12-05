"""Explicit original and horizon-aligned scores, with stable trajectory dedup."""
import numpy as np

def score(forecast, goal, action, previous, q_max, pde, mode='original', sequence=None):
    f=np.asarray(forecast,dtype=np.float32);g=np.asarray(goal,dtype=np.float32)
    a=np.asarray(action,dtype=np.float32);p=np.asarray(previous,dtype=np.float32)
    if f.ndim!=2 or not len(f) or f.shape[1]!=len(g):raise ValueError('forecast must be [H,N]')
    if mode not in ('original','aligned'):raise ValueError(mode)
    tracking=float(np.mean((f-g[None])**2))
    if sequence is None:
        effort=.01*float(np.sum(a**2))
        slew=.05*float(np.sum((a-p)**2))/(len(f) if mode=='aligned' else 1)
    else:
        seq=np.asarray(sequence,dtype=np.float32)
        if seq.shape!=(len(f),len(p)):raise ValueError('full H-step sequence required')
        prior=np.concatenate([p[None],seq[:-1]])
        effort=.01*float(np.mean(np.sum(seq**2,axis=1)))
        # original reproduces the per-decision scale; aligned is mean stage cost.
        slew=.05*float(np.sum((seq-prior)**2))/(len(f) if mode=='aligned' else 1)
    v=np.maximum(abs(f)-np.float32(q_max),0)**2 if pde=='burgers' else np.maximum(-f,0)**2+np.maximum(f-np.float32(q_max),0)**2
    return tracking+effort+slew+10*float(np.mean(v))

def stable_unique(types,sequences):
    """Exact numeric equality (including signed zero) of type and full trajectory."""
    seq=np.asarray(sequences,dtype=np.float32)
    if len(types)!=len(seq) or not np.isfinite(seq).all():raise ValueError('finite aligned trajectories required')
    first=[];inverse=[];seen={}
    for i,(kind,s) in enumerate(zip(types,seq)):
        key=(str(kind),s.shape,tuple(s.reshape(-1).tolist()))
        if key not in seen:seen[key]=len(first);first.append(i)
        inverse.append(seen[key])
    return np.asarray(first),np.asarray(inverse)

def fixed_unique_count(actions):
    a=np.asarray(actions,dtype=np.float32)
    return len({tuple(x.tolist()) for x in a})

def margin_diagnostic(reference_scores,predicted_scores):
    r=np.asarray(reference_scores,dtype=np.float64);p=np.asarray(predicted_scores,dtype=np.float64)
    if r.ndim!=1 or r.shape!=p.shape or len(r)<2:raise ValueError('matching score vectors required')
    best=np.argsort(r,kind='stable');gap=float(r[best[1]]-r[best[0]]);eps=float(np.max(abs(r-p)))
    k=int(np.argmin(p));return {'reference_gap':gap,'epsilon':eps,'sufficient_argmin_preserved':gap>2*eps,
        'argmin_agrees':k==int(best[0]),'score_regret':float(r[k]-r[best[0]]),'regret_bound':2*eps}
