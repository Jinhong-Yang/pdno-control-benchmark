"""Scenario-paired inference for full-grid heat score comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("results", type=Path)
    arg.add_argument("archived_base", type=Path)
    arg.add_argument("output", type=Path)
    arg.add_argument("--core", action="store_true")
    args = arg.parse_args()
    with np.load(args.archived_base, allow_pickle=False) as z:
        order = np.argsort(z["parent_id"].astype(str))
        ids = z["parent_id"][order].astype(str)
        base = z["episode_control_cost"][order]
    assert len(ids) == len(set(ids)) == 128
    draw = np.random.default_rng(2026120317).integers(0, len(ids), (10000, len(ids)))
    def difference(a, b):
        delta = 100*(a-b)
        boots = delta[draw].mean(axis=1)
        return {"pp": float(delta.mean()/base.mean()),
                "ci95": np.quantile(boots/base.mean(), [.025,.975]).tolist(),
                "ci95_joint_B0": np.quantile(boots/base[draw].mean(axis=1), [.025,.975]).tolist()}
    cells, summary, contrasts = {}, {}, []
    input_hashes = {"denominator": sha(args.archived_base)}
    for receipt in sorted(args.results.glob("*.json")):
        rec = json.loads(receipt.read_text())
        cfg = rec["config"]
        if args.core and (cfg["horizon"] != 8 or cfg["predictor"] == "reconstructed_state" or cfg["score"]=="specified_slew"):
            continue
        path = receipt.with_suffix(".npz")
        if rec["sha256"] != sha(path):
            raise ValueError(path)
        key = cfg["id"]
        input_hashes[key] = rec["sha256"]
        with np.load(path, allow_pickle=False) as z:
            assert np.array_equal(z["parent_id"].astype(str), ids)
            cost = z["episode_cost"]
            assert np.max(np.abs(cost-z["cost_components"].sum(axis=1))) < 1e-9
            cells[key] = cost
            exact = z["goal_switch"]<0
            score = z["selected_score"]
            residual = z["bellman_residual"]
            active = np.isfinite(residual).any()
            br = z["base_true_cost_fixed_goal"]
            rp = z["open_loop_relative_error"]
            selections = z["selected_type"]
            summary[key] = {"condition": cfg, "seconds": rec["seconds"], "mean_cost": float(cost.mean()),
                "excess_over_original_B0": difference(cost,base), "mean_components": z["cost_components"].mean(axis=0).tolist(),
                "mean_fraction_at_either_input_bound": float(z["bound_fraction"].mean()),
                "choice_fraction_first20": np.bincount(selections[:,:20].ravel(), minlength=5).tolist(),
                "choice_fraction_later": np.bincount(selections[:,20:].ravel(), minlength=5).tolist(),
                "max_open_loop_relative_error": float(np.nanmax(rp)) if np.isfinite(rp).any() else None,
                "fixed_goal_count": int(exact.sum()),
                "fixed_goal_max_Bellman_slack": float(np.max((residual-1e-9*abs(score))[exact])) if active else None,
                "fixed_goal_Bellman_violations": int(np.sum((residual>1e-9*abs(score))[exact])) if active else None,
                "all_decisions_Bellman_violations": int(np.sum(residual>1e-9*abs(score))) if active else None,
                "fixed_goal_cost_violations_vs_B0_true": int(np.sum(cost[exact] > br[exact]*(1+1e-6))) if np.isfinite(br).any() else None}
            for label in ("choice_fraction_first20", "choice_fraction_later"):
                counts = np.array(summary[key][label])
                summary[key][label] = (counts/counts.sum()).tolist()
    for pred in (["true_state"] if args.core else ["true_state","reconstructed_state"]):
        for h in ([8] if args.core else [4,8,16]):
            def get(score, remedy):
                return cells[f"{pred}_{score}_{remedy}_h{h}"]
            for remedy in ("none","steady_effort","tail","tail_feedback_remainder","tail_no_command"):
                if pred=="reconstructed_state" and remedy=="tail_no_command":
                    continue
                a, b = get("normalized",remedy),get("original",remedy)
                contrasts.append({"predictor":pred, "horizon":h, "remedy":remedy,
                                  "normalized_minus_original":difference(a,b),
                                  "normalized_minus_untreated_normalized":difference(a,get("normalized","none")),
                                  "original_minus_untreated_original":difference(b,get("original","none"))})
    primary = {r["remedy"]:r for r in contrasts if r["predictor"]=="true_state" and r["horizon"]==8}
    def passes(row):
        return row["normalized_minus_original"]["ci95"][1]<=3 and row["normalized_minus_untreated_normalized"]["ci95"][1]<-10
    decision = {"tail":passes(primary["tail"]) and primary["tail_no_command"]["normalized_minus_original"]["ci95"][1]<=3,
                "steady_effort":passes(primary["steady_effort"]), "confirmation":"pending"}
    result = {"unit":"128 paired development scenarios", "draws":10000, "rng_seed":2026120317,
              "original_B0_mean":float(base.mean()), "scope":"256-point scoring with remaining horizon clipped at the end; archived baseline provides the denominator.",
              "conditions":summary,"contrasts":contrasts,"development_readout":decision,
              "input_hashes":input_hashes,"script_sha256":sha(Path(__file__))}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    for name,r in primary.items():
        print(name,[(k,round(r[k]["pp"],3),np.round(r[k]["ci95"],3).tolist()) for k in
              ("normalized_minus_original","normalized_minus_untreated_normalized")])
    print("development",decision)
    print("fixed goal rollout",summary["true_state_normalized_tail_feedback_remainder_h8"]["fixed_goal_Bellman_violations"],
          "open-loop",summary["true_state_normalized_tail_h8"]["max_open_loop_relative_error"])


if __name__=="__main__":
    main()
