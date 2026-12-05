"""Prespecified matched control arms, hypotheses and development-based checkpoint selection."""
import argparse
import datetime
import json
from pathlib import Path

from heldout_observer import sha
from analyze_matched_fits import inspect


SYSTEMS = ("burgers","heat")
SEEDS = (11,23,37)
STRATA = {"locked_nominal":256,"locked_coefficient_ood":128,"locked_delay_dropout":128}
NAMES = {
    "Burgers continuation":("burgers","learned_normalized_tail","learned_normalized_none","less",0),
    "Burgers state reconstruction":("burgers","learned_normalized_none","true_normalized_none","greater",0),
    "Burgers propagation":("burgers","original_P_normalized_none_k10","learned_normalized_none","greater",0),
    "Burgers causal filter":("burgers","filter_normalized_none","learned_normalized_none","less",0),
    "Heat scaling":("heat","true_normalized_none","true_original_none","greater",0),
    "Heat continuation improvement":("heat","true_normalized_tail","true_normalized_none","less",0),
    "Heat continuation noninferiority":("heat","true_normalized_tail","true_original_tail","less",3),
    "Heat steady input":("heat","true_normalized_steady","true_normalized_none","less",0),
    "Heat learned model with privileged tail":("heat","original_P_normalized_tail_k10","original_P_normalized_none_k10","less",0),
    "Heat causal filter":("heat","filter_normalized_none","learned_normalized_none","less",0),
    "Heat continuous control":("heat","finite_learned_free_h8","finite_learned_grid_h8","less",0),
    "Burgers consistent training":("burgers","normalized_fit_P_normalized_none_k10","original_P_normalized_none_k10","less",0),
    "Heat consistent training":("heat","normalized_fit_B4_normalized_none_k10","original_B4_normalized_none_k10","less",0),
    "Burgers selected forecaster versus tuned feedback":("burgers","selected_P_normalized_none_k10","B0-tuned","greater",0),
}
STEADY_NI = dict(system="heat",stratum="locked_nominal",left="true_normalized_steady",right="true_original_steady",
                 alternative="less",margin_pp=3.,family="standalone auxiliary",alpha=.05)


def policies(system, selected):
    cells = []
    for kind in ("B0","B0-tuned","zero","B0-filter"):
        cells.append(dict(label=kind,kind=kind,scale="normalized",ending="none",K=10,H=8))
    for pred in ("true","learned","filter"):
        for scale in ("original","normalized"):
            endings=["none","tail"] + (["steady"] if system=="heat" and pred in ("true","learned") else [])
            for ending in endings:
                cells.append(dict(label=f"{pred}_{scale}_{ending}",kind=pred,scale=scale,ending=ending,K=10,H=8))
    families = ["original","normalized_fit"] + (["adaptive"] if system=="burgers" and selected=="adaptive" else [])
    for family in families:
        for model in (("P",) if family=="adaptive" else ("P","B4")):
            conditions = [("normalized","none",k) for k in ((10,) if family=="adaptive" else (10,50))]
            if family=="original":
                conditions += [("original","none",10)]
                if system=="heat" and model=="P":
                    conditions += [("normalized","tail",10)]
            for scale,ending,k in conditions:
                label=f"{family}_{model}_{scale}_{ending}_k{k}"
                for seed in SEEDS:
                    cells.append(dict(label=label,kind=model,scale=scale,ending=ending,K=k,H=8,family=family,seed=seed))
    return cells


def verify_freeze(root,run,dependencies="all"):
    path=run/"analysis/confirmation_policy_freeze.json"
    data=json.loads(path.read_text(encoding="utf-8"))
    if (data["status"]!="frozen before input generation" or len(data["tests"])!=14
            or data["auxiliary_tests"].get("Heat steady-input noninferiority")!=STEADY_NI):
        raise ValueError("Incomplete confirmation policy freeze")
    paths=data["source_sha256"] if dependencies=="all" else data["runtime_sources"]
    for rel in paths:
        expected=data["source_sha256"][rel]
        if sha(root/rel)!=expected:
            raise ValueError(f"Frozen dependency changed: {rel}")
    return path,data


def freeze(archive,run):
    root=archive.parents[1]
    if (run/"data/confirmation/MANIFEST.json").exists() or (run/"analysis/confirmation_policy_freeze.json").exists():
        raise FileExistsError("The confirmation design or population already exists")
    selection=inspect(archive,run,"burgers","fitted_selection_cpu")["burgers_choice"]
    if selection is None:
        raise ValueError("Matched Burgers development costs for original, adaptive and refitted P are incomplete")
    existing=json.loads((archive/"evidence/heldout_policy.json").read_text())
    jobs=json.loads((archive/"config/control_protocol.json").read_text())["jobs"]
    sources=set()
    for name in ("confirmation_design","generate_confirmation_inputs","evaluate_confirmation","analyze_confirmation","paired_costs",
                 "analyze_matched_fits","fitted_policy_development","heat_control_policy","heat_error_dose","heat_short_forecasts",
                 "heat_rollout","run_heat","burgers_continuation","burgers_model_policy","low_viscosity_resolution","modal_estimator",
                 "finite_heat_mpc","run_finite_heat_mpc","heldout_observer","train_control_models",
                 "heat_factors","burgers_factors","burgers_error_dose","burgers_moves","select_burgers_development","tune_modal_filter"):
        sources.add(run/"scripts"/(name+".py"))
    sources.update(archive/"scripts"/n for n in ("sample_heldout_inputs.py","evaluation_v2.py"))
    sources.update({root/"runs/candidate_evaluation/scripts/candidate_replay.py",root/"runs/candidate_evaluation/config/candidate_conditions.json",
                    run/"results/fitted_selection_cpu/design.json"})
    sources.update((archive/"src").rglob("*.py"))
    sources.update((root/"runs/candidate_evaluation/src/candidate_control").rglob("*.py"))
    sources.update({archive/"config/control_protocol.json",archive/"evidence/heldout_policy.json",
                    run/"analysis/heldout_observer_readout.json",run/"analysis/heat_full_readout.json",
                    run/"analysis/heat_dose_readout.json",run/"analysis/transfer/heat_factor_analysis.json",
                    run/"analysis/transfer/heat_transfer_rule.json",run/"results/finite_mpc_development/design.json",
                    run/"results/finite_mpc_development/summary.json",
                    run/"results/heat_filter_control/summary.json"})
    for p in (root/"runs/operator_models/src/pdno",):
        sources.add(p/"__init__.py")
        for sub in ("data","controllers","models","evaluation","training","physics"):
            if (p/sub).exists():
                sources.update((p/sub).rglob("*.py"))
    checkpoints={};settings={}; cells={}
    for system in SYSTEMS:
        cells[system]=policies(system,selection["selected"])
        obs = next(j["checkpoint"] for j in jobs if j["id"]=={"burgers":"RSobs_primary_K10_aligned","heat":"RSobs_NH_K10_aligned"}[system])
        sources.add(root/obs); fs=run/f"results/estimators/{system}_frozen.json";sources.add(fs)
        settings[system]=dict(observer=Path(obs).as_posix(),filter_selection=fs.relative_to(root).as_posix(),tuning=existing["B0_tuned"][system])
        for c in cells[system]:
            if "seed" not in c:continue
            method=c["kind"];seed=c["seed"];family=c["family"];key=f"{system}/{family}/{method}/{seed}"
            if key in checkpoints:continue
            if family=="normalized_fit":
                p=run/f"results/fits/{system}_{method}_{seed}_normalized_None/model.pt";receipt=p.parent/"receipt.json"
                m=json.loads(receipt.read_text());expected=m["checkpoint_sha256"];sources.add(receipt)
                expected_cell={"pde":system,"method":method,"arm":"normalized","target":None,"seed":seed}
                updates=[v["update"] for v in m["history"]]
                best=min(m["history"],key=lambda v:v["selection_score"])
                if (m["smoke"] or m["cell"]!=expected_cell or "H200" not in m["device"]
                        or (m["field_stage_cap"],m["physics_stage_cap"])!=(2000,3000)
                        or updates!=list(range(500,m["actual_updates"]+1,500))
                        or not 4500<=m["actual_updates"]<=5000 or updates[-1]!=m["actual_updates"]
                        or best["update"]!=m["best_update"] or m["fixed_observer_tensor_count"]<=0):
                    raise ValueError(receipt)
            else:
                group="original_models" if family=="original" else "selected_new_models"
                record=next(v for v in existing[group][system+"_"+method] if v["seed"]==seed)
                p=root/record["checkpoint"];expected=record["checkpoint_sha256"]
            if sha(p)!=expected:raise ValueError(p)
            checkpoints[key]=p.relative_to(root).as_posix();sources.add(p)
    for label in selection["sources"]:
        p=run/"results/fitted_selection_cpu/burgers"/(label+".json");sources.update({p,p.with_suffix(".npz")})
    tests={n:dict(system=v[0],left=v[1],right=v[2],alternative=v[3],margin_pp=v[4]) for n,v in NAMES.items()}
    for name,c in tests.items():
        available={v["label"] for v in cells[c["system"]]}|{"selected_P_normalized_none_k10","finite_learned_free_h8","finite_learned_grid_h8"}
        if c["left"] not in available or c["right"] not in available:raise ValueError(name)
    runtime={p for p in sources if p.suffix in (".py",".pt") or p.name.endswith("_frozen.json") or p.name in ("candidate_conditions.json","control_protocol.json")}
    runtime.update(root/path for path in checkpoints.values())
    runtime.update(root/v["observer"] for v in settings.values())
    spec=dict(status="frozen before input generation",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        namespace="pdno-independent-control-20261203",strata=STRATA,cells=cells,settings=settings,checkpoints=checkpoints,
        selected_burgers_P=selection,tests=tests,auxiliary_tests={"Heat steady-input noninferiority":STEADY_NI},
        source_sha256={p.relative_to(root).as_posix():sha(p) for p in sorted(sources)},
        runtime_sources=sorted(p.relative_to(root).as_posix() for p in runtime),
        inference="Each seed is averaged within parent. Paired one-sided t test with fixed original-feedback mean denominator; 14 nominal tests, Holm 0.05. Failed tests retained with p=1 for multiplicity. Pointwise paired percentile intervals over 10000 parent draws; joint-denominator sensitivity.",
        directions="The propagation contrast tests additional cost of learned propagation at fixed reconstructed information. The selected-forecaster contrast tests residual disadvantage relative to tuned feedback.",
        heat_goals="Alternating parents switch at tick 100, with exactly half switching in each stratum. Online candidate policies know only the current goal. Both finite-terminal controllers see the full matched schedule.",
        finite_terminal=dict(horizons=[8,16,32],moves=["grid","two","four","free"],predictors=["true","learned","filter"]),
        sampling="Independent, deterministic parent namespace. Six populations are generated together and used without replacements.")
    out=run/"analysis/confirmation_policy_freeze.json";out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("x",encoding="utf-8") as f:
        json.dump(spec,f,indent=2,allow_nan=False)
    print("Frozen",len(tests),"contrasts",sha(out))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    args=ap.parse_args();freeze(args.archive.resolve(),args.run.resolve())
