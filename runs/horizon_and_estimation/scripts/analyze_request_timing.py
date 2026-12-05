"""Recompute complete-request timings on the fixed observations, preserving each separate process."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from heldout_observer import save_json, sha


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def replay_inputs(run):
    directory = run / "data/fixed_requests"
    index = read(directory / "index.json")["systems"]
    replay = {}
    for system in ("burgers", "heat"):
        path = directory / (system + ".npz")
        if sha(path) != index[system]["sha256"]:
            raise ValueError(f"Fixed request observations changed for {system}")
        with np.load(path, allow_pickle=False) as values:
            replay[system] = (values["parent_id"].astype(str), values["tick"], index[system]["source_digests"])
    return replay


def trace(file, digest, row, replay, requests, candidates, dedup):
    if sha(file) != digest or row["requests"] != requests:
        raise ValueError(f"Unexpected timing digest or request count: {file.name}")
    parents, ticks, _ = replay
    order = np.arange(requests) % len(parents)
    with np.load(file, allow_pickle=False) as raw:
        ns, actions = raw["latency_ns"], raw["action_output"]
        if (ns.shape != (requests,) or ns.dtype.kind not in "iu" or (ns <= 0).any()
                or actions.shape != (requests, 2) or not np.isfinite(actions).all()
                or not np.array_equal(raw["replay_parent"].astype(str), parents[order])
                or not np.array_equal(raw["replay_tick"], ticks[order])):
            raise ValueError(f"Invalid timed requests or replay order: {file.name}")
        p50, p99 = (float(x) for x in np.quantile(ns, (.50, .99)) / 1e6)
        np.testing.assert_allclose([p50, p99], [row["p50_ms"], row["p99_ms"]], rtol=1e-12, atol=1e-12)
        mean = candidates
        if "unique_evaluated" in raw.files:
            counts = raw["unique_evaluated"]
            if (counts.shape != (requests,) or counts.dtype.kind not in "iu" or counts.min() < 1
                    or counts.max() > candidates or (not dedup and counts.min() != candidates)):
                raise ValueError(f"Invalid evaluated-candidate counts: {file.name}")
            mean = float(counts.mean())
            np.testing.assert_allclose(mean, row["mean_candidates"], rtol=0, atol=1e-12)
        elif dedup or "mean_candidates" in row:
            raise ValueError(f"Missing evaluated-candidate counts: {file.name}")
    return dict(p50_ms=p50, p99_ms=p99, mean_candidates=mean, requests=requests, raw_sha256=digest), actions


def validate_provenance(record, replay):
    expected = replay[2]
    if any(record.get(key) != digest for key, digest in expected.items()):
        raise ValueError("Timing replay provenance differs from the fixed inputs")


def original_sessions(archive, replay, spec):
    from request_timing import cells

    common = {cell["pde"] + "_" + cell["label"]:cell for cell in cells(archive, 11)}
    policy = read(archive / "evidence/heldout_policy.json")
    spec_hash, policy_hash = sha(archive / "config/request_latency.json"), sha(archive / "evidence/heldout_policy.json")
    rows = []
    for session in (1, 2, 3):
        path = archive / f"results/request_latency/session{session}/RESULT.json"
        report = read(path)
        if (report["status"] != "COMPLETE" or report["hardware"] != "NVIDIA H200 NVL"
                or report["session"] != session or report["spec_sha256"] != spec_hash
                or report["policy_freeze_sha256"] != policy_hash):
            raise ValueError(path)
        observed = set()
        for entry in report["rows"]:
            cell = entry["cell"]
            if cell["predictor"] not in ("P", "B4"):
                continue
            name, system = cell["id"], cell["pde"]
            if name not in common or name in observed or cell["seed"] != 23:
                raise ValueError(f"Unexpected original fitted condition: {name}")
            method = cell["predictor"]
            group = cell["family_label"].removesuffix("_" + method)
            reference = next(checkpoint for checkpoint in policy[group + "_models"][system + "_" + method]
                             if checkpoint["seed"] == 23)
            if (cell["K"] != common[name]["K"] or cell["score"] != common[name]["mode"]
                    or cell["checkpoint_sha256"] != reference["checkpoint_sha256"] or cell["H"] != 8):
                raise ValueError(f"Original fitted checkpoint or scoring design changed: {name}")
            observed.add(name)
            validate_provenance(entry["replay_provenance"], replay[system])
            metrics, _ = trace(path.with_name(name + ".npz"), entry["raw_sha256"], entry, replay[system],
                               spec["requests"], cell["K"], False)
            rows.append(dict(condition=name, system=system, seed=23, session=session, candidates=cell["K"],
                             score=cell["score"], checkpoint_sha256=cell["checkpoint_sha256"], **metrics))
        if observed != set(common):
            raise ValueError(f"Incomplete original session {session}")
    return rows


def fresh_sessions(archive, run, replay, spec):
    from request_timing import cells

    fitted, comparisons, processes = [], [], []
    protocol_sha = sha(archive / "config/request_latency.json")
    recorder_sha = sha(run / "scripts/request_timing.py")
    for seed in (11, 23, 37):
        planned = cells(archive, seed)
        for session in (1, 2, 3):
            path = run / f"results/request_timing/seed{seed}_session{session}/summary.json"
            report = read(path)
            if (report["smoke"] or report["hardware"] != "NVIDIA H200 NVL" or report["seed"] != seed
                    or report["session"] != session or report["source_sha256"] != recorder_sha
                    or report["original_protocol_sha256"] != protocol_sha or len(report["rows"]) != len(planned)):
                raise ValueError(path)
            processes.append(dict(seed=seed, session=session, pid=report["fresh_process_pid"], summary_sha256=sha(path)))
            order = np.random.default_rng(spec["order_seed"] + session).permutation(len(planned))
            traces = {}
            for index, entry in zip(order, report["rows"]):
                cell = planned[index]
                system = cell["pde"]
                name = system + "_" + cell["label"]
                suffix = "_dedup" if cell["dedup"] else "_full"
                if entry["id"] != name + suffix or entry["cell"] != cell:
                    raise ValueError(f"Frozen checkpoint, condition or timing order differs: {name}")
                validate_provenance(entry["replay"], replay[system])
                measurements, actions = trace(path.with_name(name + suffix + ".npz"), entry["sha256"], entry,
                                              replay[system], spec["requests"], cell["K"], cell["dedup"])
                item = dict(condition=name, system=system, seed=seed, session=session, candidates=cell["K"],
                            score=cell["mode"], checkpoint_sha256=cell["checkpoint_sha256"], **measurements)
                if seed == 23:
                    traces[name, cell["dedup"]] = (item, actions)
                else:
                    fitted.append(item)
            reported_pairs = {row["condition"]:row for row in report["comparisons"]}
            names = sorted({name for name, dedup in traces if dedup})
            if set(reported_pairs) != {name + "_dedup" for name in names}:
                raise ValueError(f"Candidate-deduplication pairs differ: {path}")
            for name in names:
                full, original_actions = traces[name, False]
                unique, unique_actions = traces[name, True]
                differing = int(np.any(original_actions != unique_actions, axis=1).sum())
                reductions = {q: 1 - unique[q + "_ms"] / full[q + "_ms"] for q in ("p50", "p99")}
                checked = reported_pairs[name + "_dedup"]
                if differing != checked["different_request_outputs"]:
                    raise ValueError(f"Action difference count changed: {name}")
                for q, value in reductions.items():
                    np.testing.assert_allclose(value, checked["fraction_" + q + "_reduction"], rtol=0, atol=1e-12)
                comparisons.append(dict(condition=name, system=full["system"], seed=seed, session=session,
                                        full=full, unique=unique, different_outputs=differing, fraction_reduction=reductions))
    return fitted, comparisons, processes


def summarize(rows):
    by_fit = defaultdict(list)
    for row in rows:
        by_fit[row["condition"], row["seed"]].append(row)
    summary = []
    for (condition, seed), sessions in sorted(by_fit.items()):
        if sorted(r["session"] for r in sessions) != [1, 2, 3]:
            raise ValueError(f"Missing session for seed {seed} in {condition}")
        summary.append(dict(condition=condition, seed=seed, **{
            q:dict(median=float(np.median([r[q] for r in sessions])), minimum=min(r[q] for r in sessions),
                   maximum=max(r[q] for r in sessions)) for q in ("p50_ms", "p99_ms")}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    archive, run = args.archive.resolve(), args.run.resolve()
    spec = read(archive / "config/request_latency.json")
    replay = replay_inputs(run)
    original = original_sessions(archive, replay, spec)
    fitted, dedup, processes = fresh_sessions(archive, run, replay, spec)
    all_fits = original + fitted
    if (len(all_fits), len(dedup), len(processes)) != (144, 36, 9):
        raise ValueError("Incomplete timing measurements")
    process_ids={int(record["pid"]) for record in processes}
    if len(process_ids)!=len(processes) or min(process_ids)<1:
        raise ValueError("Inspect the original process identities for the nine separate measurements")
    result = dict(device="NVIDIA H200 NVL", fixed_inputs_sha256=sha(run / "data/fixed_requests/index.json"),
                  original_protocol_sha256=sha(archive / "config/request_latency.json"), requests_per_condition=spec["requests"],
                  fitted_sessions=all_fits, fitted_three_session_ranges=summarize(all_fits),
                  candidate_deduplication=dedup, fresh_processes=processes)
    save_json(run / "analysis/complete_request_timing.json", result)
    print(len(all_fits), "fitted-model session conditions;", len(dedup), "paired deduplication measurements")


if __name__ == "__main__":
    main()
