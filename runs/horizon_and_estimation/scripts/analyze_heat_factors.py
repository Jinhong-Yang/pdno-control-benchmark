"""Fit the specified cluster-robust model and seal a heat-only transfer rule."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def interval(v):
    return np.quantile(v,[.025,.975]).tolist()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    rows=[];X=[];y=[];clusters=[];pooled=[];hashes={};xs=[]
    ids=set()
    for f in sorted(args.inputs.glob("*.json")):
        m=json.loads(f.read_text())
        path=f.with_suffix(".npz")
        assert m["sha256"]==sha(path)
        h,rho,s=m["horizon"],m["decay"],m["input_level"]
        with np.load(path,allow_pickle=False) as z:
            parents=z["parent_id"].astype(str).tolist()
            assert len(set(parents))==64 and not ids.intersection(parents)
            ids.update(parents)
            base=z["base_episode_cost"]
            cost=lambda key:z[key+"_episode_cost"]
            gen=z["generation"]
            denominator=base.mean()
            N=100*(cost("normalized_none")-cost("original_none"))/denominator
            Nt=100*(cost("normalized_tail")-cost("original_tail"))/denominator
            tail=100*(cost("normalized_tail")-cost("normalized_none"))/denominator
            draw=np.random.default_rng(2026120400+len(rows)).integers(64,size=(10000,64))
            A=np.column_stack([np.ones(64),np.full(64,np.log(h)),np.log(gen[:,8]),gen[:,0]])
            X.append(A);y.append(N);clusters.extend([len(rows)]*64)
            xs.append(np.column_stack([np.ones(64),np.log(gen[:,9]),gen[:,0]]))
            pooled.append(Nt[draw].mean(axis=1))
            row={"horizon":h,"decay":rho,"design_input":s,"mean_r":float(gen[:,9].mean()),
                 "mean_steady_input":float(gen[:,0].mean()),"redrawn_targets":int(gen[:,5:7].sum()),
                 "mean_steady_input_projection_error":float(gen[:,7].mean()),"B0":float(denominator),
                 "N":float(N.mean()),"N_ci95":interval(N[draw].mean(axis=1)),
                 "N_ci95_joint_B0":interval(N[draw].mean(axis=1)*denominator/base[draw].mean(axis=1)),
                 "N_tail":float(Nt.mean()),"N_tail_ci95":interval(Nt[draw].mean(axis=1)),
                 "tail_effect":float(tail.mean()),"tail_effect_ci95":interval(tail[draw].mean(axis=1)),
                 "saturation":{},"choice_by_value":{}}
            for key in ("original_none","normalized_none","original_tail","normalized_tail"):
                row["saturation"][key]=float(z[key+"_bound_fraction"].mean())
                val=z[key+"_selected_type"]
                row["choice_by_value"][key]=[(np.bincount(v.ravel(),minlength=5)/v.size).tolist()
                                              for v in (val[:,:20],val[:,20:])]
            rows.append(row)
            hashes[path.name]=m["sha256"]
    assert len(rows)==75 and len(ids)==4800
    assert len({(r["decay"],r["horizon"],r["design_input"]) for r in rows})==75
    X=np.vstack(X);y=np.concatenate(y);clusters=np.array(clusters)
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    u=y-X@beta
    score=np.stack([X[clusters==g].T@u[clusters==g] for g in range(75)])
    bread=np.linalg.inv(X.T@X)
    cov=bread@(score.T@score)@bread*75/74*(len(y)-1)/(len(y)-X.shape[1])
    def ci(v):
        v=np.asarray(v)
        mean=v@beta
        half=student.ppf(.975,74)*np.sqrt(v@cov@v)
        return [float(mean-half),float(mean+half)]
    cis=[ci(v) for v in np.eye(4)]
    diff=ci([0,1,-1,0])
    width=.5*abs(beta[1])
    common=bool(np.prod(cis[1])>0 and diff[0]>=-width and diff[1]<=width)
    nt_avg=np.stack(pooled).mean(axis=0)
    ratio=sum(r["N_tail"]>3 for r in rows)/75
    result={"conditions":rows,"parents":len(ids),"draws":10000,"regression_variables":["intercept","log_horizon","log_rate","mean_steady_input"],
            "coefficients":beta.tolist(),"ci95_cluster_t":cis,"difference_horizon_minus_rate_ci95":diff,
            "clusters":75,"covariance":"CR1 sandwich, t(74)","horizon_ratio_supported":common,
            "equal_cell_mean_N_tail":float(np.mean([v["N_tail"] for v in rows])),
            "equal_cell_mean_N_tail_ci95":interval(nt_avg),"fraction_cells_over_three_pp":ratio,
            "tail_average_criterion":bool(interval(nt_avg)[1]<=1 and ratio<=.10),
            "monotonicity_within_decay_and_input":{},"approximate_diagonal_cells":[],
            "inputs_sha256":hashes,"script_sha256":sha(Path(__file__))}
    for rho in (.2,.5,1.,2.,4.):
        for s in (.3,.6,.9):
            group=sorted((r for r in rows if r["decay"]==rho and r["design_input"]==s),key=lambda r:r["horizon"])
            diff_n=np.diff([r["N"] for r in group])
            result["monotonicity_within_decay_and_input"][f"{rho},{s}"]={"increasing":bool(np.all(diff_n>=0)),"decreasing":bool(np.all(diff_n<=0))}
            result["approximate_diagonal_cells"].extend({"rho":rho,"horizon":r["horizon"],"s":s,"actual_mean_r":r["mean_r"]}
                                                for r in group if rho*r["horizon"] in (8,16,32))
    args.output.mkdir(parents=True,exist_ok=True)
    out=args.output/"heat_factor_analysis.json"
    serialized=json.dumps(result,indent=2,allow_nan=False)
    if out.exists() and out.read_text()!=serialized:
        raise ValueError("A different completed heat analysis already exists")
    out.write_text(serialized, encoding="utf-8")
    # The rule classifies by the sign of the reduced heat regression. No
    # reaction-diffusion inputs, response labels, or class frequencies enter it.
    theta=np.linalg.lstsq(np.vstack(xs),y,rcond=None)[0]
    rule={"terms":["intercept","log(mean_r)","mean_steady_input"],"coefficients":theta.tolist(),
          "prediction":"harmful iff fitted score > 0, otherwise harmless","heat_analysis_sha256":sha(out),
          "scope":"prospective transfer" if common else "descriptive replication only"}
    rulepath=args.output/"heat_transfer_rule.json"
    content=json.dumps(rule,indent=2,allow_nan=False)
    if rulepath.exists():
        if rulepath.read_text()!=content:
            raise ValueError("Cannot replace a sealed rule")
    else:
        with rulepath.open("x",encoding="utf-8") as f:
            f.write(content)
    print("n",len(ids),"coeff",beta,"horizon-minus-rate",diff,"common ratio",common,"pooled tail",interval(nt_avg),"rule",sha(rulepath))


if __name__=="__main__":
    main()
