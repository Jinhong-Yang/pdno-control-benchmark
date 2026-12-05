"""One fresh-process H200 request-latency session on a shared opened-state replay."""
from pathlib import Path
import sys,json,time,datetime,threading,subprocess,platform,os,argparse,gc
R=Path(__file__).resolve().parents[1];ROOT=R.parents[1]
import evaluation_v2 as e
from common_snapshots import build,OBS_KEYS,sha
from batch_objective import batch_score
from tuned_linear import nominal_lqr_action as tuned
import numpy as np
import torch

def roster(f):
 rows=[]
 for pde in ('burgers','heat'):
  for group in ('original','selected_new'):
   for method in ('P','B4'):
    c=next(m.copy() for m in f[group+'_models'][pde+'_'+method] if m['seed']==23)
    for design in ('baseline','selected'):
     d=f['baseline_design'] if design=='baseline' else f['selected_design'][pde]
     rows.append({**c,'id':f'{pde}_{group}_{method}_{design}','K':d['K'],'H':8,'score':d['score'],'family_label':group+'_'+method,'design_label':design})
  for design in ('baseline','selected'):
   d=f['baseline_design'] if design=='baseline' else f['selected_design'][pde]
   rows.append({'pde':pde,'predictor':'RS-true','id':f'{pde}_RStrue_{design}','K':d['K'],'H':8,'score':d['score'],'family_label':'RStrue','design_label':design})
  for mode in ('original','tuned'):
   rows.append({'pde':pde,'predictor':'B0','id':f'{pde}_B0_{mode}','K':10,'H':8,'score':'original','B0_modes':7 if mode=='original' else f['B0_tuned'][pde]['modes'],'B0_R':.1 if mode=='original' else f['B0_tuned'][pde]['input_weight'],'family_label':'B0_'+mode,'design_label':'single'})
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--session',type=int,required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();assert args.session in (1,2,3)
 assert torch.cuda.is_available()
 spec=json.loads((R/'config/request_latency.json').read_text());fp=R/'evidence/heldout_policy.json';f=json.loads(fp.read_text());out=R/('results/request_latency_smoke' if args.smoke else 'results/request_latency')/f'session{args.session}';assert not out.exists();out.mkdir(parents=True)
 if args.smoke:spec={**spec,'requests':20,'warmup_extra':2}
 replay={p:build(p,2 if args.smoke else 64,(0,50,100,150)) for p in ('burgers','heat')};cells=roster(f);order=np.random.default_rng(spec['order_seed']+args.session).permutation(len(cells));cells=[cells[i] for i in order]
 if args.smoke:cells=[c for c in cells if c['id'] in ('burgers_original_P_baseline','heat_original_B4_selected','burgers_RStrue_selected','heat_RStrue_selected','heat_B0_tuned')]
 telemetry=[];stop=threading.Event();label={'condition':'initializing'}
 def monitor():
  query='timestamp,name,driver_version,pstate,clocks.current.graphics,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu,memory.used'
  while not stop.is_set():
   try:v=subprocess.check_output(['nvidia-smi','--query-gpu='+query,'--format=csv,noheader,nounits'],text=True,timeout=5).strip()
   except Exception as err:v=type(err).__name__
   telemetry.append({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'condition':label['condition'],'raw_csv':v});stop.wait(1)
 thread=threading.Thread(target=monitor,daemon=True);thread.start();rows=[];overall=time.perf_counter()
 try:
  with torch.inference_mode():
   for c in cells:
    label['condition']=c['id'];snap,provenance=replay[c['pde']];n=len(snap['tick']);pde=c['pde'];K=c['K'];qmax=1.2 if pde=='burgers' else e.QMAX_HEAT
    checkpoint=ROOT/c['checkpoint'] if c.get('checkpoint') else None
    if checkpoint:assert sha(checkpoint)==c['checkpoint_sha256'];model=e.load_controller(c['predictor'],pde,c['seed'],checkpoint,torch.device('cuda'))
    else:model=None
    solvers={float(nu):e.BurgersHorizonCUDA(np.array([float(nu)]),K) for nu in np.unique(snap['material'][:,0])} if c['predictor']=='RS-true' and pde=='burgers' else None
    x,tau=e._grid(pde,torch.device('cuda'));obslist=[{**{k:snap[k][i] for k in OBS_KEYS},'goal_field':snap['goal'][i]} for i in range(n)]
    def request(i):
     obs=obslist[i];previous=snap['previous'][i];nominal=tuned(obs,pde,previous,modes=c.get('B0_modes',7),input_weight=c.get('B0_R',.1))
     if c['predictor']=='B0':return nominal
     actions=e.candidates(pde,previous,np.asarray(nominal,np.float32),K)
     if c['predictor']=='RS-true':
      solver=solvers[float(snap['material'][i,0])] if solvers else None
      future=e.fixed_forecasts(snap['state'][i:i+1],actions[None],pde,snap['material'][i:i+1],8,solver)
     else:future=model(e.observation_batch([obs]),torch.as_tensor(actions[None],device='cuda'),x,tau).cpu().numpy()
     goal=np.zeros((1,128),np.float32) if pde=='burgers' else e.restrict_field(snap['goal'][i],'heat')[None]
     values=batch_score(future,goal,actions[None],previous[None],qmax,pde,c['score']);selected=actions[int(np.argmin(values[0]))]
     applied=e.project_box_slew(selected,previous,-1 if pde=='burgers' else 0,1,.15 if pde=='burgers' else .1)
     assert np.isfinite(applied).all();return applied
    # Cover every parent-dependent gain cache, then additional fixed warmup.
    for i in range(n+spec['warmup_extra']):request(i%n)
    torch.cuda.synchronize();active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip().splitlines();assert len(active)==1,'GPU sharing detected'
    durations=np.empty(spec['requests'],np.int64);outputs=np.empty((spec['requests'],2),np.float32);ticks=np.empty(spec['requests'],np.int16)
    started=time.perf_counter()
    for j in range(spec['requests']):
     i=j%n;before=time.perf_counter_ns();outputs[j]=request(i);durations[j]=time.perf_counter_ns()-before;ticks[j]=snap['tick'][i]
    elapsed=time.perf_counter()-started;assert np.all(durations>0);ms=durations.astype(float)/1e6
    path=out/f"{c['id']}.npz";np.savez_compressed(path,latency_ns=durations,action_output=outputs,replay_parent=snap['parent_id'][np.arange(spec['requests'])%n],replay_tick=ticks)
    row={'cell':c,'session':args.session,'requests':len(ms),'p50_ms':float(np.quantile(ms,.5)),'p95_ms':float(np.quantile(ms,.95)),'p99_ms':float(np.quantile(ms,.99)),'p999_ms':float(np.quantile(ms,.999)),'max_ms':float(ms.max()),'fraction_above_10ms':float(np.mean(ms>10)),'fraction_above_20ms':float(np.mean(ms>20)),'wall_seconds':elapsed,'raw_sha256':sha(path),'replay_provenance':provenance}
    rows.append(row);(out/'PROGRESS.json').write_text(json.dumps({'status':'RUNNING','rows':rows},indent=2)+'\n');print('request_latency',args.session,len(rows),c['id'],round(row['p50_ms'],4),round(row['p99_ms'],4),flush=True)
    del solvers,model;gc.collect();torch.cuda.empty_cache()
    if time.perf_counter()-overall>spec['session_budget_hours']*3600:raise SystemExit('request_latency sessionbudget')
 finally:
  stop.set();thread.join(timeout=6);(out/'TELEMETRY.json').write_text(json.dumps(telemetry,indent=2)+'\n')
 info=time.get_clock_info('perf_counter');result={'status':'COMPLETE','session':args.session,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'rows':rows,'seconds':time.perf_counter()-overall,'hardware':torch.cuda.get_device_name(0),'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'CPU_affinity':sorted(os.sched_getaffinity(0)),'perf_counter':{'implementation':info.implementation,'resolution_seconds':info.resolution,'monotonic':info.monotonic,'adjustable':info.adjustable},'clock_control':'Observed only; no administrator clock/power changes. Existing GPU was exclusive to this process.','policy_freeze_sha256':sha(fp),'script_sha256':sha(__file__),'spec_sha256':sha(R/'config/request_latency.json'),'telemetry_sha256':sha(out/'TELEMETRY.json')}
 if args.smoke:result['status']='SMOKE_PASS_NOT_TIMING_EVIDENCE'
 (out/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print('request_latency_SESSION_COMPLETE',args.session,round(result['seconds'],2),flush=True)
if __name__=='__main__':main()
