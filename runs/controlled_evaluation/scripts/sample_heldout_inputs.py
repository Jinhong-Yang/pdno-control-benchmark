"""Fresh initial-condition/goal cohort, generated only after policy freeze."""
from pathlib import Path
import sys,json,hashlib,datetime
R=Path(__file__).resolve().parents[1];ROOT=R.parents[1]
sys.path[:0]=[str(ROOT/'runs/operator_models/src'),str(ROOT/'experiments/operator_benchmark/src')]
import numpy as np
from scipy.linalg import solve_banded
from pdno.data.generate import _rng_for,_burgers_initial,_heat_initial,_dirichlet_actuators,draw_burgers_nu,draw_heat_kappa
from pdno.data.nonnegative_heat import positive_heat_initial
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def initial_record(meta,pde,positive=True):
 rng=_rng_for(meta['parent_id']);n=256
 if pde=='burgers':
  nu=draw_burgers_nu(meta,rng);q=_burgers_initial(rng,n)
  return {'state_true':q[None].astype(np.float32),'nu':np.float32(nu),'dx':np.float32(1/n)}
 kappa=draw_heat_kappa(meta,rng);decay=rng.uniform(.2,.5)
 q=(positive_heat_initial if positive else _heat_initial)(rng,n)
 # Locked archived data used200generationticks; reproduce RNG consumption
 # before reachable goals, without generating irrelevant random-action paths.
 rng.uniform(-.1,.1,size=(200,2))
 basis=_dirichlet_actuators(n);r=kappa*(n+1)**2;ab=np.zeros((3,n));ab[0,1:]=-r;ab[1]=2*r+decay;ab[2,:-1]=-r
 goal=solve_banded((1,1),ab,rng.uniform(.25,.65,size=2)@basis);after=goal.copy();tick=-1
 if meta['split']=='locked_nominal' and int(meta['role_index'])%2==0:
  after=solve_banded((1,1),ab,rng.uniform(.25,.65,size=2)@basis);tick=100
 return {'state_true':q[None].astype(np.float32),'kappa':np.float32(kappa),'decay':np.float32(decay),'dx':np.float32(1/(n+1)),'goal':goal.astype(np.float32),'goal_step_field':after.astype(np.float32),'goal_step_tick':np.int16(tick)}

def main():
 freeze=R/'evidence/heldout_policy.json';f=json.loads(freeze.read_text());assert f['status']=='FROZEN_BEFORE_FRESH_GENERATION'
 assert f['generator_sha256']==sha(__file__),'Generator changed afterpolicyfreeze'
 out=R/'data/heldout_inputs';assert not out.exists();out.mkdir(parents=True)
 old_ids=set()
 for base in [ROOT/'experiments/operator_benchmark/data',ROOT/'runs/operator_models/data']:
  for p in base.rglob('trajectories.npz'):
   with np.load(p,allow_pickle=False) as z:old_ids.update(z['parent_id'].astype(str))
 rows=[];allparents=[]
 for pde in ('burgers','heat'):
  for role,n in [('locked_nominal',256),('locked_coefficient_ood',128),('locked_delay_dropout',128)]:
   records=[];parents=[]
   for i in range(n):
    pid=f'pdno-access-fresh-confirmation-20261201:{pde}:{role}:{i:06d}';assert pid not in old_ids and pid not in allparents
    h=int.from_bytes(hashlib.sha256(pid.encode()).digest()[:7],'big');meta={'parent_id':pid,'split':role,'role_index':i,'initial_condition_seed':h,'physical_parameter_seed':h+1,'disturbance_seed':h+2}
    records.append(initial_record(meta,pde));parents.append(meta);allparents.append(pid)
   arrays={k:np.stack([r[k] for r in records]) for k in records[0]};arrays.update(parent_id=np.array([m['parent_id'] for m in parents]),role=np.array([role]*n),role_index=np.arange(n),disturbance_seed=np.array([m['disturbance_seed'] for m in parents],dtype=np.int64),initial_condition_seed=np.array([m['initial_condition_seed'] for m in parents],dtype=np.int64),physical_parameter_seed=np.array([m['physical_parameter_seed'] for m in parents],dtype=np.int64))
   assert np.isfinite(arrays['state_true']).all()
   if pde=='heat':assert arrays['state_true'].min()>=0
   p=out/f'{pde}_{role}.npz';np.savez_compressed(p,**arrays)
   rows.append({'pde':pde,'role':role,'n':n,'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p),'parents':parents})
 assert len(allparents)==1024 and len(set(allparents))==1024
 (out/'MANIFEST.json').write_text(json.dumps({'status':'GENERATED_AFTER_POLICY_FREEZE_NOT_EVALUATED','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'generator_sha256':sha(__file__),'policy_freeze_sha256':sha(freeze),'archived_parent_ids_checked':len(old_ids),'new_parent_count':1024,'rows':rows,'scope':'Independent pseudorandom parent namespace; same nominal/shift/observation distributions. Fresh test must not alter model/policy choices. Continuousrawtruth is used byplant/referenceonly, notdeployablegate.'},indent=2)+'\n');print('FRESH1024_GENERATED')
if __name__=='__main__':main()
