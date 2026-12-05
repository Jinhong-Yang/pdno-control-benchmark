"""Recalculate the paired physical-to-field gradient ratio at every recorded optimization step."""
import argparse
import json
from pathlib import Path

import numpy as np

from heldout_observer import save_json, sha


def audit(folder, material_index=None):
    receipt_path = folder / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    trace_path = folder / "model.gradients.npz"
    model_digest = sha(folder / "model.pt")
    model_matches = model_digest == receipt["checkpoint_sha256"]
    if not model_matches and material_index is not None:
        base, files = material_index
        logical = (folder / "model.pt").resolve().relative_to(base).as_posix()
        binding = files[logical]
        model_matches = (binding["sha256"] == model_digest and binding["original_sha256"] == receipt["checkpoint_sha256"]
                         and bool(binding["tensor_state_sha256"]))
    if sha(trace_path) != receipt["gradient_history_sha256"] or not model_matches:
        raise ValueError("Model or gradient digest mismatch: " + folder.name)
    with np.load(trace_path, allow_pickle=False) as trace:
        updates = trace["update"]
        field, physics, weights, recorded = (trace[name].astype(np.float64) for name in
                                             ("field_gradient", "physics_gradient", "actual_weight", "achieved_ratio"))
    if not all(value.shape == updates.shape and np.isfinite(value).all() and (value > 0).all()
               for value in (field, physics, weights, recorded)):
        raise ValueError("Missing or invalid gradient norm: " + folder.name)
    warm_updates = max(row["update"] for row in receipt["history"] if not row["physics_stage"])
    if not np.array_equal(updates, np.arange(warm_updates + 1, receipt["actual_updates"] + 1)):
        raise ValueError("Incomplete step coverage: " + folder.name)
    reconstructed = weights * physics / field
    np.testing.assert_allclose(reconstructed, recorded, rtol=2e-7, atol=0)
    percentiles = np.quantile(recorded, [0, .25, .5, .75, 1])
    np.testing.assert_allclose(percentiles, receipt["achieved_ratio_quantiles"], rtol=1e-12, atol=0)
    target = receipt["cell"]["target"]
    within = bool(abs(percentiles[2] / target - 1) <= .2)
    if within != receipt["ratio_check"]:
        raise ValueError("Median criterion differs from the model receipt")
    return dict(cell=receipt["cell"], ratio_denominator="norm of the gradient of the normalized field MSE",
                field_only_updates=warm_updates, balanced_updates=len(updates), actual_updates=receipt["actual_updates"],
                selected_update=receipt["best_update"], target=target, observed_quantiles=percentiles.tolist(),
                weight_quantiles=np.quantile(weights, [0, .25, .5, .75, 1]).tolist(),
                reconstructed_median=float(np.median(reconstructed)), relative_median_error=float(percentiles[2] / target - 1),
                max_absolute_reconstruction_error=float(np.max(np.abs(reconstructed - recorded))), passes_median_criterion=within,
                model_sha256=receipt["checkpoint_sha256"], gradient_sha256=sha(trace_path), receipt_sha256=sha(receipt_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inputs", type=Path, help="Distributed tensor manifest for portable model files")
    args = parser.parse_args()
    material = (args.inputs.resolve().parent, json.loads(args.inputs.read_text(encoding="utf-8"))) if args.inputs else None
    cells = [audit(path.parent, material) for path in sorted(args.fits.glob("*/model.gradients.npz"))]
    if not cells:
        raise ValueError("No per-batch gradient traces found")
    seen = {(cell["cell"]["pde"], cell["cell"]["arm"], cell["target"], cell["cell"]["seed"]) for cell in cells}
    expected = {(pde, arm, target, seed) for pde in ("heat", "burgers") for arm in ("balance", "residual")
                for target in (.3, 1.) for seed in (11, 23, 37)}
    if len(cells) != len(seen) or not seen <= expected:
        raise ValueError("Unexpected or duplicate fit")
    report = dict(complete_fits=len(cells), planned_fits=len(expected), complete_family=seen == expected,
                  optimization_steps=sum(c["balanced_updates"] for c in cells), cells=cells,
                  interpretation="The maintained ratio is a construction and implementation check. Closed-loop effects require matched evaluation.")
    if args.output:
        save_json(args.output, report)
    print(f"{len(cells)} of {len(expected)} fits, {report['optimization_steps']} per-update ratios independently recomputed")


if __name__ == "__main__":
    main()
