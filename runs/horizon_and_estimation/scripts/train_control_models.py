"""Frozen-observer training with consistent scores or per-batch gradient balancing."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from heldout_observer import device_status, jread, save_json, sha


def score(predictions, goal, actions, previous, bound, pde, normalized):
    from pdno.controllers.objectives import candidate_cost
    if not normalized:
        return candidate_cost(predictions,goal,actions,previous,bound,q_min=0. if pde=="heat" else None)
    tracking=(predictions-goal[:,None,None,:]).square().mean(dim=(-2,-1))
    effort=.01*actions.square().sum(dim=-1)
    slew=.05*(actions-previous[:,None,:]).square().sum(dim=-1)/predictions.shape[-2]
    violation=(F.relu(-predictions).square()+F.relu(predictions-bound).square() if pde=="heat"
               else F.relu(predictions.abs()-bound).square())
    return tracking+effort+slew+10*violation.mean(dim=(-2,-1))


def relabel(data):
    actions=data["candidate_action"].float()
    diff=actions-data["previous_applied_action"].float()[:,None,:]
    h=data["future_field"].shape[-2]
    data["teacher_cost"]=data["teacher_cost"].float()-.05*(1-1/h)*diff.square().sum(dim=-1)
    if "teacher_best_index" in data:
        data["teacher_best_index"]=data["teacher_cost"].argmin(dim=1)


@torch.no_grad()
def validation(model, dataset, iqr, pde, x, tau, bound, normalized):
    from pdno.training.fit import _obs
    model.eval()
    numerator=torch.zeros((),device=x.device)
    denominator=torch.zeros_like(numerator)
    regrets=[]; agreements=[]
    for first in range(0,len(dataset["candidate_action"]),32):
        ix=torch.arange(first,min(first+32,len(dataset["candidate_action"])),device=x.device)
        obs=_obs(dataset,ix)
        actions=dataset["candidate_action"][ix].float()
        pred=model(obs,actions,x,tau)
        truth=dataset["future_field"][ix].float()
        numerator+=(pred-truth).square().sum()
        denominator+=truth.square().sum()
        estimated=score(pred,dataset["goal"][ix].float(),actions,obs["previous_applied_action"].float(),bound,pde,normalized)
        teacher=dataset["teacher_cost"][ix].float()
        choice=estimated.argmin(dim=1)
        regrets.append((teacher.gather(1,choice[:,None]).ravel()-teacher.min(dim=1).values)/max(iqr,1e-4))
        agreements.append((choice==teacher.argmin(dim=1)).float())
    nr=float(torch.sqrt(numerator/denominator.clamp_min(1e-12)))
    regret=float(torch.cat(regrets).double().mean())
    return {"selection_score":.5*(nr+regret),"validation_field_nrmse":nr,
            "validation_normalized_teacher_regret_mean":regret,"validation_argmin_agreement":float(torch.cat(agreements).mean())}


def grad_norm(loss, parameters):
    gradients=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
    squares=[g.detach().square().sum() for g in gradients if g is not None]
    return torch.stack(squares).sum().sqrt()


def load_data(path, device, smoke):
    if not smoke:
        from pdno.training.fit import _load
        return _load(path,device)
    with np.load(path,allow_pickle=False) as z:
        return {k:torch.as_tensor(z[k][:4],device=device) for k in z.files if k!="parent_id"}


def fit(cell, paths, dest, device, smoke):
    from pdno.training import confirmatory as c
    c._seed(cell["seed"])
    train=load_data(paths["train"],device,smoke)
    val=load_data(paths["validation"],device,smoke)
    pde,method=cell["pde"],cell["method"]
    normalized=cell["arm"]=="normalized"
    bridge=[]
    if normalized:
        for dataset in (train,val):
            raw=dataset["teacher_cost"][:4].clone()
            fields=dataset["future_field"][:4].float()
            goal=dataset["goal"][:4].float()
            action=dataset["candidate_action"][:4].float()
            previous=dataset["previous_applied_action"][:4].float()
            bound=float(dataset["q_max"].max())
            direct=score(fields,goal,action,previous,bound,pde,True)
            old=score(fields,goal,action,previous,bound,pde,False)
            relabel(dataset)
            # The stored teacher's tracking grid may have independent rounding.
            # Test the changed term at both scores, retaining that original residual.
            gap=((dataset["teacher_cost"][:4]-raw)-(direct-old)).abs().max().item()
            if gap>5e-6:
                raise ValueError(("normalized teacher correction",gap))
            bridge.append({"score_change_max_abs_error":gap,"original_teacher_max_abs_error":(raw-old).abs().max().item(),
                           "normalized_teacher_max_abs_error":(dataset["teacher_cost"][:4]-direct).abs().max().item()})
    dim=33 if pde=="burgers" else 32
    model=(c.ActionFactorizedOperator if method=="P" else c.CandidateConditionedOperator)(pde,dim,rank=32).to(device)
    c._load_observer(model,paths["observer"])
    x,tau=c._grid(pde,device)
    tc=train["teacher_cost"].float().flatten()
    iqr=float(torch.quantile(tc,.75)-torch.quantile(tc,.25))
    temperature=max(.1*iqr,1e-4)
    qscale=max(float(torch.sqrt(train["initial_field"].float().square().mean())),1e-3)
    material=train["material_context"].float()
    scale=max(qscale/.16,float(material[:,0].max())*(32*np.pi)**2*qscale,1e-3,
              qscale**2 if pde=="burgers" else float(material[:,1].max())*qscale)
    parameters=[p for p in model.parameters() if p.requires_grad]
    warm,physics,interval,batch=(1,1,1,2) if smoke else (2000,3000 if normalized else 18000,500,64)
    optimizer=torch.optim.AdamW(parameters,lr=1e-3,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=warm+physics)
    best=np.inf; step=0; history=[]; ratio_rows=[];best_step=None
    qmax=float(train["q_max"].max())
    for is_physics,steps in ((False,warm),(True,physics)):
        stale=0
        for local_step in range(1,steps+1):
            step+=1
            model.train()
            ix=torch.randint(0,len(train["candidate_action"]),(batch,),device=device)
            obs=c._obs(train,ix)
            acts=train["candidate_action"][ix].float()
            optimizer.zero_grad(set_to_none=True)
            pred=model(obs,acts,x,tau)
            field=F.mse_loss(pred,train["future_field"][ix].float())/qscale**2
            ini,sensor=c.observation_consistency_loss(model,obs,train["initial_field"][ix].float(),qscale)
            which=torch.randint(acts.shape[1],(len(ix),),device=device)
            chosen=acts[torch.arange(len(ix),device=device),which][:,None,:]
            bc=c.boundary_condition_diagnostic(model,obs,chosen)
            extra=torch.zeros((),device=device); rank=torch.zeros_like(extra)
            if is_physics:
                predicted=score(pred,train["goal"][ix].float(),acts,obs["previous_applied_action"].float(),qmax,pde,normalized)
                rank=c.ranking_kl(predicted,train["teacher_cost"][ix].float(),temperature)
                xx=torch.rand((len(ix),32),device=device)
                tt=torch.rand((len(ix),32),device=device).clamp_min(.02)
                residual,balance,bc=c.pde_residual_loss(model,obs,chosen,xx,tt)
                residual=residual/scale**2;balance=balance/scale**2
                if normalized:
                    ramp=min(1.,local_step/max(1.,.2*physics))
                    extra=ramp*.01*(residual+balance)
                else:
                    phys=residual if cell["arm"]=="residual" else balance
                    norm_data=grad_norm(field,parameters)
                    norm_phys=grad_norm(phys,parameters)
                    if not torch.isfinite(norm_data+norm_phys) or min(float(norm_phys),float(norm_data))<=0:
                        raise ValueError(("Undefined per-batch gradient ratio",step,float(norm_data),float(norm_phys)))
                    weight=(cell["target"]*norm_data/norm_phys).detach()
                    extra=weight*phys
                    ratio_rows.append([step,float(norm_data),float(norm_phys),float(weight),float(weight*norm_phys/norm_data)])
            loss=field+ini+sensor+bc+.1*rank+extra
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.)
            optimizer.step(); scheduler.step()
            if step%interval==0 or step==warm+physics:
                valid=validation(model,val,iqr,pde,x,tau,qmax,normalized)
                if not np.isfinite(valid["selection_score"]):
                    raise ValueError("Nonfinite validation score")
                history.append({"update":step,"physics_stage":is_physics,"field":float(field.detach()),"rank":float(rank.detach()),
                                "loss":float(loss.detach()),**valid})
                significant=valid["selection_score"]<.995*best
                if valid["selection_score"]<best:
                    best=valid["selection_score"];best_step=step
                    c._save_checkpoint(dest,model,{"method":method,"pde":pde,"seed":cell["seed"],"rank":32,
                                     "steps":step,"observer_checkpoint":str(paths["observer"]),"training_arm":cell["arm"],
                                     "validation":valid,"selection_score":best})
                stale=0 if significant else stale+1
                if stale>=5:
                    break
    output=torch.load(dest,map_location="cpu",weights_only=True)["state_dict"]
    fixed=torch.load(paths["observer"],map_location="cpu",weights_only=True)["state_dict"]
    names=[k for k in fixed if k.startswith(("encoder.","initial_head."))]
    assert names and all(torch.equal(fixed[k],output[k]) for k in names)
    info={"history":history,"actual_updates":step,"best_update":best_step,"fixed_observer_tensor_count":len(names),
          "teacher_score_checks":bridge,"field_stage_cap":warm,"physics_stage_cap":physics}
    if ratio_rows:
        a=np.asarray(ratio_rows)
        info["achieved_ratio_quantiles"]=np.quantile(a[:,-1],[0,.25,.5,.75,1]).tolist()
        info["ratio_check"]=bool(abs(np.median(a[:,-1])/cell["target"]-1)<=.20)
        if not info["ratio_check"]:
            raise ValueError(info["achieved_ratio_quantiles"])
        np.savez_compressed(dest.with_suffix(".gradients.npz"),update=a[:,0].astype(int),field_gradient=a[:,1],
                            physics_gradient=a[:,2],actual_weight=a[:,3],achieved_ratio=a[:,4])
    return info


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--group",choices=["normalized","balanced","both"],default="both")
    args=ap.parse_args()
    archive=args.archive.resolve()
    root=archive.parents[1]
    source=root/"runs"/"operator_models"/"src"
    sys.path.insert(0,str(source))
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.smoke:
        device=torch.device("cpu");name="CPU smoke"
    else:
        gpu,active=device_status()
        if active:
            raise SystemExit("Requested H200 already occupied")
        device=torch.device("cuda")
        name=torch.cuda.get_device_name(0)
        assert "H200" in name
    spec=jread(archive/"config"/"physics_weights.json")
    cells=[]
    for pde in ("burgers","heat"):
        for seed in (11,23,37):
            for method in ("P","B4"):
                cells.append(dict(pde=pde,seed=seed,method=method,arm="normalized",target=None))
    for pde in ("burgers","heat"):
        for arm in ("residual","balance"):
            for target in (.3,1.):
                for seed in (11,23,37):
                    cells.append(dict(pde=pde,seed=seed,method="P",arm=arm,target=target))
    if args.smoke:
        cells=[v for v in cells if v["seed"]==11 and
               ((v["arm"]=="normalized" and ((v["pde"]=="burgers")==(v["method"]=="P")))
                or (v["arm"]=="balance" and v["pde"]=="heat" and v["target"]==1.)
                or (v["arm"]=="residual" and v["pde"]=="burgers" and v["target"]==.3))]
    cells=[v for v in cells if args.group=="both" or (v["arm"]=="normalized")== (args.group=="normalized")]
    args.output.mkdir(parents=True,exist_ok=True)
    parent_code={f.name:sha(f) for f in (Path(__file__),source/"pdno"/"training"/"confirmatory.py",
                                        source/"pdno"/"training"/"losses.py",source/"pdno"/"controllers"/"objectives.py")}
    checked={}
    for cell in cells:
        base=next(j for j in spec["jobs"] if j["pde"]==cell["pde"] and j["arm"]=="data")
        paths={key:root/base[key] for key in ("train","validation","observer")}
        data_hash={}
        for k,path in paths.items():
            if path not in checked:
                checked[path]=sha(path)
            assert checked[path]==base[k+"_sha256"]
            data_hash[k]=checked[path]
        ident="_".join(str(cell[k]) for k in ("pde","method","seed","arm","target"))
        folder=args.output/ident;folder.mkdir(exist_ok=True)
        checkpoint=folder/"model.pt";receipt=folder/"receipt.json"
        if receipt.exists():
            prev=jread(receipt)
            assert prev["cell"]==cell and prev["checkpoint_sha256"]==sha(checkpoint) and prev["inputs"]==data_hash
            assert prev["code_sha256"]==parent_code and prev["smoke"]==args.smoke
            continue
        if checkpoint.exists():
            raise RuntimeError("Incomplete fit requires inspection: "+ident)
        if not args.smoke:
            _,active=device_status()
            if len(active)>(1 if torch.cuda.is_initialized() else 0):
                raise SystemExit("Another process now occupies the H200")
        start=time.perf_counter()
        info=fit(cell,paths,checkpoint,device,args.smoke)
        receipt_data={"cell":cell,"smoke":args.smoke,"device":name,"code_sha256":parent_code,
                      "seconds":time.perf_counter()-start,"inputs":data_hash,"checkpoint_sha256":sha(checkpoint),
                      "gradient_history_sha256":sha(checkpoint.with_suffix(".gradients.npz")) if cell["arm"]!="normalized" else None,**info}
        save_json(receipt,receipt_data)
        print(ident,info["actual_updates"],info["best_update"],round(receipt_data["seconds"],1),flush=True)


if __name__=="__main__":
    main()
