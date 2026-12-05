"""Run registered development episodes as each Burgers physical-loss checkpoint arrives."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from fitted_policy_development import candidates
from heldout_observer import sha
from run_burgers_fit_controls_cpu import BATCH, evaluate, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    archive, run = args.archive.resolve(), args.run.resolve()
    sys.path.insert(0, str(archive / "scripts"))
    import evaluation_v2 as evaluator

    output = run / "results/fitted_development_cpu/burgers"
    anchor = read(output / "original_P_s11_k10.json")["identity"]
    programs = dict(read(run / "results/fitted_selection_cpu/design.json")["sources"])
    scripts = Path(__file__).resolve().parent
    for name in ("run_burgers_fit_controls_cpu.py", "fitted_policy_development.py"):
        programs[name] = sha(scripts / name)
    source = evaluator.legacy.source_for("burgers")
    source_sha = sha(source)
    if (programs != anchor["code_sha256"] or source_sha != anchor["population_sha256"]
            or anchor["batch"] != BATCH or anchor["n"] != 128):
        raise ValueError("Development solver, population or batching differs from the matched baseline")
    jobs = []
    for cell in candidates(archive, run, "burgers", "physics"):
        family, method, seed, checkpoint, expected = cell
        if family == "data_only":
            continue
        for count in (10, 50):
            label = f"{family}_{method}_s{seed}_k{count}"
            receipt = output / (label + ".json")
            job = (archive, run, *cell, count, source, source_sha, programs)
            if receipt.exists():
                evaluate(job)
            else:
                jobs.append(job)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for label in pool.map(evaluate, jobs):
            print(label, flush=True)
    print(f"Completed {len(jobs)} new policy/seed conditions; group contrasts use all three seeds.", flush=True)


if __name__ == "__main__":
    main()
