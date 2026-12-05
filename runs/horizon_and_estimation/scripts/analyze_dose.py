"""Scenario-paired dose response, matching every intervention to measured field errors."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from run_heat import sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("run",type=Path)
    p.add_argument("system",choices=["burgers","heat"]);p.add_argument("--figure",type=Path);a=p.parse_args()
    r=a.run;folder=r/"results"/(a.system+"_error_dose")
    audit=json.loads((folder/"endpoint_audit.json").read_text());assert audit["passed"]
    basefile=a.archive/"results/factorial_records"/a.system/"B0_archived.npz"
    with np.load(basefile,allow_pickle=False) as z:
        ix=np.argsort(z["parent_id"].astype(str),kind="stable");ids=z["parent_id"][ix].astype(str);base=z["episode_control_cost"][ix]
    draw=np.random.default_rng(2026120357).integers(0,len(ids),(10000,len(ids)))
    assert len(ids)==len(set(ids))==128
    def contrast(delta):
        x=100*delta;boots=x[draw].mean(1)
        return dict(pp=float(x.mean()/base.mean()),ci95=np.quantile(boots/base.mean(),[.025,.975]).tolist(),
                    ci95_joint_B0=np.quantile(boots/base[draw].mean(1),[.025,.975]).tolist())
    modes=("original","normalized","continuation") if a.system=="heat" else ("original","normalized")
    shots={};summary=[];source_hash={};by_dose={}
    for branch,doses in [("state",(0.,.25,.5,.75,1.,1.5,2.)),("operator",(0.,.5,1.,2.,4.))]:
        for score in modes:
            for dose in doses:
                by_seed=[];by_metrics=[]
                for seed in ((23,) if branch=="state" else (11,23,37)):
                    label=f"{branch}_{dose:g}_{score}_s{seed}".replace(".","p")
                    path=folder/(label+".npz");meta=json.loads(path.with_suffix(".json").read_text())
                    ident=meta["identity"]
                    assert (ident["branch"],ident["dose"],ident["score"],ident["seed"])==(branch,dose,score,seed)
                    assert meta["result_sha256"]==sha(path);source_hash[label]=meta["result_sha256"]
                    with np.load(path,allow_pickle=False) as z:
                        assert np.array_equal(z["parent_id"].astype(str),ids)
                        cost=z["episode_cost"];arr=z["diagnostics"]
                        assert np.allclose(z["components"].sum(1),cost) and np.isfinite(arr).all()
                        assert np.all(arr[:,:,2]>=-1.e-10)
                        by_seed.append(cost.copy())
                        # Express truncated-score regret as the mean H-stage score for both systems.
                        regret=arr[:,:,2]
                        if a.system=="heat" and score!="continuation":
                            regret=regret/np.minimum(8,200-np.arange(200))[None,:]
                        by_metrics.append(np.column_stack([arr[:,:,0].sum(1),arr[:,:,1].sum(1),regret.mean(1),arr[:,:,3].mean(1),
                            (arr[:,:,4]>arr[:,:,5]).mean(1),arr[:,:,6].mean(1),arr[:,:,7].mean(1)]))
                arr=np.stack(by_metrics).mean(0);cost=np.stack(by_seed).mean(0)
                metrics=dict(nrmse=float(np.sqrt(arr[:,0].sum()/arr[:,1].sum())),
                             mean_true_score_regret=float(arr[:,2].mean()),argmin_agreement=float(arr[:,3].mean()),
                             fraction_margin_exceeds_span=float(arr[:,4].mean()),violation_active_decisions=float(arr[:,6].mean()))
                if a.system=="heat":
                    metrics["negative_initial_location_fraction"]=float(arr[:,5].mean())
                shots[branch,score,dose]=cost
                row=dict(branch=branch,score=score,dose=dose,excess=contrast(cost-base),
                         change_from_zero=contrast(cost-shots[branch,score,0.]),**metrics)
                summary.append(row);by_dose[branch,score,dose]=row
    threshold={}
    for score in modes:
        two=[by_dose["operator",score,v] for v in (2.,4.)]
        passed=[v["dose"] for v in two if v["change_from_zero"]["ci95"][0]>1.]
        threshold[score]=dict(minimum_tested_dose=min(passed) if passed else None,
              both_intervals_within_one_point=all(max(abs(x) for x in v["change_from_zero"]["ci95"])<=1 for v in two))
    change=(shots["state","normalized",1.]-shots["state","normalized",0.])-(shots["state","original",1.]-shots["state","original",0.])
    target=r/"analysis"/(a.system+"_dose_readout.json")
    result=dict(system=a.system,parents=len(ids),bootstrap_draws=len(draw),base_mean=float(base.mean()),original_B0_sha256=sha(basefile),
                input_sha256=source_hash,code_sha256=sha(Path(__file__)),thresholds=threshold,state_contrast_difference_in_differences=contrast(change),rows=summary)
    target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    if a.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(7.2,3.1),layout="constrained")
        colors={"original":"#305e82","normalized":"#b55f29","continuation":"#37775b"}
        for ax,branch,title in zip(axes,("state","operator"),("State reconstruction","Operator forecast")):
            for mode in modes:
                rows=[v for v in summary if v["branch"]==branch and v["score"]==mode]
                x=np.array([v["nrmse"] for v in rows]);y=np.array([v["change_from_zero"]["pp"] for v in rows])
                ci=np.array([v["change_from_zero"]["ci95"] for v in rows])
                name={"original":"Original","normalized":"Normalized","continuation":"Normalized + B0 tail"}[mode]
                ax.plot(x,y,marker="o",ms=3,lw=1.2,color=colors[mode],label=name)
                ax.fill_between(x,ci[:,0],ci[:,1],alpha=.13,color=colors[mode],linewidth=0)
                if mode=="normalized":
                    for xx,yy,row in zip(x,y,rows):
                        ax.annotate(f"{row['dose']:g}",(xx,yy),xytext=(2,3),textcoords="offset points",fontsize=6,color=colors[mode])
            ax.axhline(0,color="#555555",lw=.6);ax.set_title(title,fontsize=10);ax.set_xlabel("Forecast nRMSE on visited decisions",fontsize=8)
            ax.tick_params(labelsize=8);ax.spines[["top","right"]].set_visible(False)
        axes[0].set_ylabel("Cost change from zero dose (pp)",fontsize=8);axes[1].legend(fontsize=7,loc="best",frameon=False)
        a.figure.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.figure,bbox_inches="tight");plt.close(fig)
    print(json.dumps({"thresholds":threshold,"score_scaling_by_state_dose":result["state_contrast_difference_in_differences"]}))


if __name__=="__main__":
    main()
