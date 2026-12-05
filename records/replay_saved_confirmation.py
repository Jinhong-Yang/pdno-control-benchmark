"""Recalculate the registered comparisons from executed endpoints in the release."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from check_confirmation_inputs import check, digest, disk_path, read


def copy_record(source, dest):
    source, dest = disk_path(source), disk_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def receipt_for_replay(source, endpoint, cell, row, parents, lineage, expected):
    receipt = read(source)
    identity = receipt["identity"]
    if (identity["policy_sha256"] != lineage["executed_policy_sha256"]
            or identity["population_sha256"] != row["sha256"]
            or (identity["system"], identity["stratum"], identity["cell"]) !=
               (row["system"], row["stratum"], cell)):
        raise ValueError(f"Unexpected executed identity for {source.parent.name}")
    if receipt["endpoint_sha256"] != expected or digest(endpoint) != expected:
        raise ValueError(f"Changed executed endpoint for {source.parent.name}")
    with np.load(disk_path(endpoint), allow_pickle=False) as arrays:
        if set(arrays.files) != {"parent_id", "components", "episode_cost"}:
            raise ValueError("Unexpected endpoint fields")
        costs = arrays["episode_cost"]
        components = arrays["components"]
        if (costs.shape != parents.shape or components.shape != (len(parents), 4)
                or not np.array_equal(arrays["parent_id"].astype(str), parents)
                or not np.isfinite(components).all() or not np.isfinite(costs).all()
                or not np.allclose(components.sum(axis=1), costs, rtol=5e-12, atol=1e-13)):
            raise ValueError(f"Changed parent order or cost accounting for {source.parent.name}")
    return dict(receipt, executed_identity=identity,
                identity=dict(identity, policy_sha256=lineage["portable_policy_sha256"]))


def compare(reference, computed, path="results"):
    if isinstance(reference, dict):
        if not isinstance(computed, dict) or reference.keys() != computed.keys():
            raise ValueError("Different fields in " + path)
        for key, value in reference.items():
            compare(value, computed[key], f"{path}.{key}")
    elif isinstance(reference, list):
        if not isinstance(computed, list) or len(reference) != len(computed):
            raise ValueError("Different result count in " + path)
        for index, value in enumerate(reference):
            compare(value, computed[index], f"{path}[{index}]")
    elif isinstance(reference, float):
        if not math.isclose(computed, reference, rel_tol=1e-10, abs_tol=1e-13):
            raise ValueError("Different numerical estimate in " + path)
    elif computed != reference:
        raise ValueError("Different result in " + path)


def reproduce(root, output):
    study = root / "runs/horizon_and_estimation"
    archive = root / "runs/controlled_evaluation"
    reference = root / "records/estimates/confirmation_readout.json"
    saved = read(reference)
    check(root)
    lineage = read(root / "records/independent_design/lineage.json")
    if (saved["policy_sha256"] != lineage["executed_policy_sha256"]
            or saved["input_manifest_sha256"] != lineage["executed_population_manifest_sha256"]):
        raise ValueError("The saved analysis uses a different experiment")
    populations = study / "data/confirmation"
    spec = study / "analysis/confirmation_policy_freeze.json"
    policy = read(spec)
    rows = read(populations / "MANIFEST.json")["rows"]
    sources = read(root / "SOURCE_DIGESTS.json")
    program = study / "scripts/analyze_confirmation.py"
    origin = sources[program.relative_to(root).as_posix()]
    if origin["executed_sha256"] != saved["script_sha256"] or origin["source_sha256"] != digest(program):
        raise ValueError("The executed and distributed inference programs have inconsistent lineage")
    groups = {(item["system"], item["stratum"]): item for item in saved["endpoints"]}
    if len(saved["endpoints"]) != 6 or len(groups) != 6:
        raise ValueError("Expected all six executed populations")
    with tempfile.TemporaryDirectory(prefix="pdno_saved_confirmation_") as tmp:
        work = Path(tmp)
        copy_record(spec, work / spec.relative_to(study))
        for source in disk_path(populations).iterdir():
            copy_record(source, work / populations.relative_to(study) / source.name)
        failures = saved["execution_failures"]
        for failure in failures.values():
            log = (study / failure["log"]).resolve()
            if not log.is_relative_to(study) or digest(log) != failure["sha256"]:
                raise ValueError("Missing evidence for a recorded evaluation failure")
            copy_record(log, work / log.relative_to(study))
        for row in rows:
            system, role = row["system"], row["stratum"]
            group = groups[(system, role)]
            with np.load(disk_path(populations / row["file"]), allow_pickle=False) as arrays:
                parents = arrays["parent_id"].astype(str)
            if len(parents) != group["parents"] or len(parents) != row["n"]:
                raise ValueError("Unexpected executed population size")
            folder = study / "results/confirmation" / system / role
            observed = set()
            for cell in policy["cells"][system]:
                label = cell["label"]
                if f"{system}/{role}/{label}" in failures:
                    continue
                name = label + (f"_s{cell['seed']}" if "seed" in cell else "")
                endpoint = folder / name / "endpoint.npz"
                receipt = folder / name / "receipt.json"
                mapped = receipt_for_replay(receipt, endpoint, cell, row, parents, lineage, group["raw"][name])
                dest = work / receipt.relative_to(study)
                copy_record(endpoint, work / endpoint.relative_to(study))
                disk_path(dest).write_text(json.dumps(mapped, allow_nan=False), encoding="utf-8")
                observed.add(name)
            if observed != group["raw"].keys():
                raise ValueError("Unexpected or missing archived policy conditions")
            if system == "heat" and f"heat/{role}/finite_mpc" not in failures:
                finite = study / "results" / ("finite_mpc_confirmation_" + role)
                for source in disk_path(finite).iterdir():
                    copy_record(source, work / finite.relative_to(study) / source.name)
        arguments = [sys.executable, str(program), str(archive), str(work)]
        if failures:
            listing = work / "failures.json"
            listing.write_text(json.dumps(failures), encoding="utf-8")
            arguments.extend(["--failures", str(listing)])
        subprocess.run(arguments, cwd=root, check=True)
        current = read(work / "analysis/confirmation_readout.json")
        if (current["policy_sha256"] != lineage["portable_policy_sha256"]
                or current["input_manifest_sha256"] != lineage["portable_population_manifest_sha256"]
                or current["script_sha256"] != digest(program)):
            raise ValueError("The archived replay did not use the distributed policy and inference program")
        identities = {"policy_sha256", "input_manifest_sha256", "script_sha256"}
        compare({k:v for k,v in saved.items() if k not in identities},
                {k:v for k,v in current.items() if k not in identities})
    if output:
        dest = output.resolve()
        if dest.is_relative_to(root) or dest.exists():
            raise ValueError("Choose a new output file outside the benchmark")
        disk_path(dest.parent).mkdir(parents=True, exist_ok=True)
        with disk_path(dest).open("x", encoding="utf-8") as stream:
            json.dump(dict(executed_policy_sha256=lineage["executed_policy_sha256"], replay=current),
                      stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Verified {len(saved['primary'])} nominal and {len(saved['shift_and_stress'])} shift/stress contrasts, "
          f"{len(saved['auxiliary'])} standalone test(s), all {len(saved['absolute'])} arm costs, and derived estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    reproduce(options.root.resolve(), options.output)
