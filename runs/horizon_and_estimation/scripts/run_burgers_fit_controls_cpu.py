"""Evaluate finished Burgers fits on the fixed development parents with the common CPU solver."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from analyze_matched_fits import inspect
from fitted_policy_development import candidates
from heldout_observer import save_json, sha
from select_burgers_development import closed_loop, numerical_check


SEEDS = {11, 23, 37}
BATCH = 32


class CandidateGrid:
    """Supply the requested candidate count to the frozen K=10 CPU selection evaluator."""
    def __init__(self, evaluator, count):
        self.evaluator = evaluator
        self.count = count

    def __getattr__(self, name):
        return getattr(self.evaluator, name)

    def candidates(self, system, previous, feedback, original_count):
        if system != "burgers" or original_count != 10:
            raise ValueError("The selection evaluator changed its candidate interface")
        commands = self.evaluator.candidates(system, previous, feedback, self.count)
        if commands.shape != (self.count, 2):
            raise ValueError("Unexpected candidate grid shape")
        return commands


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(job):
    archive, run, family, method, seed, checkpoint, expected, count, source, source_sha, programs = job
    sys.path.insert(0, str(archive/"scripts"))
    import evaluation_v2 as evaluator
    label = f"{family}_{method}_s{seed}_k{count}"
    output = run/"results/fitted_development_cpu/burgers"/(label+".npz")
    receipt = output.with_suffix(".json")
    identity = dict(family=family,seed=seed,cell=dict(kind=method,K=count,H=8,scale="normalized",ending="none",penalty=10),
                    code_sha256=programs,checkpoint_sha256=expected,population_sha256=source_sha,n=128,batch=BATCH)
    if sha(checkpoint) != expected:
        raise ValueError(f"Checkpoint changed for {label}")
    if receipt.exists():
        saved = read(receipt)
        if saved["identity"] != identity or saved["result_sha256"] != sha(output):
            raise ValueError(f"Completed evaluation changed for {label}")
        return label
    with np.load(source, allow_pickle=False) as pop:
        data = {k:pop[k] for k in ("parent_id","nu","role","disturbance_seed")}
        data["state_true"] = pop["state_true"][:,:1]
    ix = np.argsort(data["parent_id"].astype(str),kind="stable")[:128]
    wrapped = CandidateGrid(evaluator,count)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        discrepancy = numerical_check()
        model = evaluator.load_controller(method,"burgers",seed,checkpoint,torch.device("cpu"))
        chunks = [closed_loop(wrapped,model,data,ix[j:j+BATCH]) for j in range(0,128,BATCH)]
    rows = {k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]}
    if (len(set(rows["parent_id"].astype(str)))!=128 or not np.array_equal(rows["parent_id"],data["parent_id"][ix].astype(str))
            or rows["actions"].shape!=(128,200,2) or not np.isfinite(rows["components"]).all()
            or not np.array_equal(rows["episode_cost"],rows["components"].sum(1))
            or np.any((rows["selected_index"]<0)|(rows["selected_index"]>=count))):
        raise ValueError(f"Development trajectory validation failed for {label}")
    prior = run/"results/fitted_selection_cpu/burgers"/output.name
    prior_digest = None
    if prior.is_file():
        prior_meta = read(prior.with_suffix(".json"))
        prior_digest = sha(prior)
        if prior_digest!=prior_meta["result_sha256"] or prior_meta["identity"]["checkpoint_sha256"]!=expected:
            raise ValueError(prior)
        with np.load(prior,allow_pickle=False) as ref:
            if set(ref.files)!=set(rows) or any(not np.array_equal(rows[k],ref[k]) for k in rows):
                raise ValueError(f"CPU replay differs from the frozen K=10 selection for {label}")
    tmp = output.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**rows)
    os.replace(tmp,output)
    save_json(receipt,dict(identity=identity,result_sha256=sha(output),device="CPU",
                           seconds=time.perf_counter()-start,spectral_step_maximum_absolute_discrepancy=discrepancy,
                           identical_to_selection_record=prior_digest))
    return label


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    archive,run=args.archive.resolve(),args.run.resolve()
    sys.path.insert(0,str(archive/"scripts"))
    import evaluation_v2 as evaluator
    source=evaluator.legacy.source_for("burgers")
    source_sha=sha(source)
    selection=read(run/"analysis/burgers_selection.json")["burgers_choice"]
    prior_sources=read(run/"results/fitted_selection_cpu/design.json")["sources"]
    here=Path(__file__).resolve().parent
    programs={**prior_sources,Path(__file__).name:sha(__file__),"fitted_policy_development.py":sha(here/"fitted_policy_development.py")}
    if sha(here/"select_burgers_development.py")!=prior_sources["select_burgers_development.py"]:
        raise ValueError("The selection solver changed")
    pool=candidates(archive,run,"burgers","all")
    by_family={}
    for family,method,seed,_,_ in pool:
        by_family.setdefault((family,method),set()).add(seed)
    roster=[entry for entry in pool if by_family[entry[:2]]==SEEDS]
    (run/"results/fitted_development_cpu/burgers").mkdir(parents=True,exist_ok=True)
    jobs=[(archive,run,*cell,count,source,source_sha,programs) for count in (10,50) for cell in roster]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for label in workers.map(evaluate,jobs):
            print(label,flush=True)
    report=inspect(archive,run,"burgers","fitted_development_cpu")
    if report["burgers_choice"]["selected"]!=selection["selected"] or any(
        not np.isclose(value,selection["candidate_mean_costs"][key],rtol=0,atol=1e-12)
        for key,value in report["burgers_choice"]["candidate_mean_costs"].items()):
        raise ValueError("Existing selection means did not replay")
    report.update(arithmetic="CPU reference plant; all compared fits use the same arithmetic",
                  confirmation_design_sha256=sha(run/"analysis/confirmation_policy_freeze.json"),
                  development_solver_sha256=sha(__file__),selection_source_sha256=sha(run/"analysis/burgers_selection.json"),
                  finish_scope="Completed seed triples, development population only")
    save_json(run/"analysis/burgers_matched_cpu.json",report)
    print("Development",report["arms_observed"],"policy/seed conditions,",report["complete_seed_groups"],"complete groups",flush=True)

if __name__=="__main__":
    main()
