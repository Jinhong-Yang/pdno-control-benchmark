"""Read out the sealed reaction–diffusion study after all 36 cells finish."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_heat import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path);ap.add_argument("output",type=Path)
    a=ap.parse_args();out=a.directory/"results";inputs=a.directory/"inputs"
    freeze=inputs/"prediction_freeze.json";record=json.loads(freeze.read_text())
    freeze_sha=sha(freeze);groups=record["cohorts"]
    assert len(groups)==37 and sum(g["role"]=="development" for g in groups)==1
    expected=[out/(g["label"]+".json") for g in groups]
    if not all(p.exists() for p in expected):
        raise SystemExit(f"Awaiting {sum(not p.exists() for p in expected)} sealed cohorts")
    rng=np.random.default_rng(2026120345)
    ids=set();cells=[];dev={}
    for g in groups:
        source=inputs/g["file"];raw=out/(g["label"]+".npz")
        rec=json.loads(raw.with_suffix(".json").read_text())
        assert sha(source)==g["sha256"]==rec["input_sha256"] and sha(raw)==rec["result_sha256"] and rec["freeze_sha256"]==freeze_sha
        with np.load(raw,allow_pickle=False) as v, np.load(source,allow_pickle=False) as definition:
            people=v["parent_id"].astype(str)
            assert len(people)==g["n"]==len(set(people)) and not ids.intersection(people)
            assert np.array_equal(people,definition["parent_id"].astype(str))
            ids.update(people)
            for method in rec["arms"]:
                assert np.allclose(v[method+"_cost"],v[method+"_components"].sum(1),rtol=1e-12)
            if g["role"]=="development":
                exact=float(np.max(v["tail_feedback_cost"]-v["base_true_cost"]*(1+1e-6)))
                slack=float(np.max(v["tail_feedback_bellman"]))
                assert exact<=0 and slack<=0
                dev={"n":g["n"],"max_cost_slack":exact,"max_Bellman_slack":slack,"max_refinement_relative_l2":
                         {k:float(v[k].max()) for k in ("temporal_4","temporal_8","spatial_128","spatial_256")}}
                continue
            stable=v["stable"];assert np.array_equal(stable,definition["rate"]>0)
            slices={}
            for stratum,select in (("stable",stable),("unstable",~stable)):
                n=int(select.sum())
                if n==0:
                    slices[stratum]={"n":0}
                    continue
                stored={arm:v[arm+"_cost"][select] for arm in rec["arms"]}
                b=stored["base"];draw=rng.integers(0,n,(10000,n))
                def contrast(x,y):
                    delta=100*(stored[x]-stored[y]);s=delta[draw].mean(1)
                    return {"pp":float(delta.mean()/b.mean()),"ci95":np.quantile(s/b.mean(),[.025,.975]).tolist(),
                            "ci95_joint_B0":np.quantile(s/b[draw].mean(1),[.025,.975]).tolist()}
                slices[stratum]={"n":n,"B0_mean":float(b.mean()),"N":contrast("normalized","original"),
                    "normalized_tail_minus_normalized":contrast("tail","normalized"),
                    "excess_vs_B0":{arm:contrast(arm,"base") for arm in rec["arms"]},
                    "saturated_fraction":{arm:float(v[arm+"_saturation"][select].mean()) for arm in rec["arms"]}}
            n=slices["stable"]["N"]
            harm=n["ci95"][0]>0.;safe=n["ci95"][1]<3.
            cells.append({"cell":g["label"],"mu":g["mu"],"design_input":g["design_input"],"horizon":g["horizon"],
                          "mean_r":g["mean_r"],"mean_steady_input":g["mean_realized_input"],"predicted_harm":g["predicted_harm"],
                          "predicted_pp":g["predicted_pp"],"harmful_prediction_would_score":harm,"harmless_prediction_would_score":safe,
                          "hit":harm if g["predicted_harm"] else safe,"strata":slices,"sha256":rec["result_sha256"]})
    rate=np.mean([c["hit"] for c in cells]);a_harm=np.mean([c["harmful_prediction_would_score"] for c in cells])
    a_safe=np.mean([c["harmless_prediction_would_score"] for c in cells]);constant=max(a_harm,a_safe)
    supported=bool(record["both_classes_at_least_quarter"] and rate>=.75 and rate-constant>=.15)
    result={"predictions_sha256":freeze_sha,"heat_rule_sha256":record["rule_sha256"],"developed_on_heat":True,
            "development":dev,"independent_confirmation_parents":len(ids)-dev["n"],"draws_per_cell":10000,"cells":cells,
            "predicted_classes":{label:sum(c["predicted_harm"]==value for c in cells) for label,value in (("harmful",True),("harmless",False))},
            "both_predicted_classes_at_least_quarter":record["both_classes_at_least_quarter"],"hits":sum(c["hit"] for c in cells),
            "hit_fraction":float(rate),"always_predict_harmful_hit_fraction":float(a_harm),"always_predict_harmless_hit_fraction":float(a_safe),
            "excess_over_better_constant_pp":float(100*(rate-constant)),"passes_transfer_criteria":supported,
            "unstable_parents":sum(c["strata"]["unstable"]["n"] for c in cells),"rule_scope":"Descriptive, as heat horizon-rate reduction failed."}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="cells"}))


if __name__=="__main__":
    main()
