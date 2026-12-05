"""Causal snapshots drawn from factorial B0 replay, independent of tested predictor."""
from pathlib import Path
import sys,hashlib
R=Path(__file__).resolve().parents[1];ROOT=R.parents[1]
sys.path[:0]=[str(ROOT/'runs/candidate_evaluation/scripts')]
import candidate_replay as x
import numpy as np
OBS_KEYS=('sensor_value','sensor_mask','sensor_age','instrument_image','image_mask','goal_coefficients','material_context','previous_applied_action','applied_action_history','image_age','image_valid')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(pde,n=64,ticks=(0,50,100,150)):
 data,source=x.load_population(pde);lookup={str(p):i for i,p in enumerate(data['parent_id'])}
 trajectory=R/'results/factorial'/pde/'B0_archived/n128.npz'
 with np.load(trajectory,allow_pickle=False) as z:
  ids=np.argsort(z['parent_id'].astype(str),kind='stable')[:n];pids=z['parent_id'][ids].astype(str);states=z['state_true'][ids];actions=z['action_applied'][ids];goals=z['goal'][ids]
 out={k:[] for k in OBS_KEYS};out.update({k:[] for k in ['parent_id','tick','state','goal','previous','nominal','material']})
 for b,pid in enumerate(pids):
  i=lookup[pid];mat=np.array([float(data['nu'][i]),-1,1,.15,.02,.16,1.2,128],np.float32) if pde=='burgers' else np.array([float(data['kappa'][i]),float(data['decay'][i]),0,1,.1,.02,.16,128],np.float32)
  sch=x._schedule(pid,200,False);sensors=np.zeros((200,16),np.float32);images=[None]*200
  for tick in range(max(ticks)+1):
   sensors[tick]=x._sensor_at(states[b,tick],pde,sch['sensor_noise'][tick])
   if not sch['image_drop'][tick]:images[tick]=x._image_at(states[b,tick],pde,sch,tick)
   if tick not in ticks:continue
   obs,prev=x._obs_for_tick(list(actions[b,:tick]),tick,pde,mat,goals[b,tick],sch,sensors,images)
   for k in OBS_KEYS:out[k].append(obs[k])
   for k,v in {'parent_id':pid,'tick':tick,'state':states[b,tick],'goal':goals[b,tick],'previous':prev,'nominal':x.nominal_lqr_action(obs,pde,prev),'material':mat}.items():out[k].append(v)
 return {k:np.asarray(v) for k,v in out.items()},{'trajectory':trajectory.relative_to(ROOT).as_posix(),'trajectory_sha256':sha(trajectory),'population':source.relative_to(ROOT).as_posix(),'population_sha256':sha(source),'helper_sha256':sha(__file__)}
