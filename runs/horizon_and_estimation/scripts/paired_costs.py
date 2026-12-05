"""Parent-paired excess cost on the fixed original-feedback mean and joint resampling sensitivity."""
import numpy as np
from scipy.stats import t as student


def paired(left, right, original, draws, alternative=None, margin=0.0):
    left, right, original = (np.asarray(x, dtype=np.float64) for x in (left, right, original))
    if not (left.ndim == 1 and left.shape == right.shape == original.shape and len(left) >= 2):
        raise ValueError("Expected three aligned per-parent cost arrays")
    if not all(np.isfinite(x).all() for x in (left, right, original)) or np.any(original <= 0):
        raise ValueError("Invalid costs or zero normalization")
    denom = original.mean()
    delta = 100.0 * (left - right) / denom
    sampled = delta[draws].mean(1)
    joint = sampled * denom / original[draws].mean(1)
    estimate = float(delta.mean())
    result = dict(pp=estimate, ci95=np.quantile(sampled, [.025, .975]).tolist(),
                  ci95_joint_B0=np.quantile(joint, [.025, .975]).tolist(), n=len(delta))
    if alternative is not None:
        if alternative not in ("less", "greater"):
            raise ValueError("Expected a one-sided alternative")
        # A positive margin tests the paired cost difference in pp against that margin.
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        statistic = (estimate - margin) * (1 if alternative == "greater" else -1)
        result.update(alternative=alternative, null_boundary_pp=float(margin),
                      p=float(student.sf(statistic / se, len(delta) - 1)) if se > 0 else
                      (0.0 if statistic > 0 else 1.0))
    return result


def holm(rows):
    """Adjust every prespecified test, reserving an unobserved test's multiplicity slot."""
    keys = sorted(rows, key=lambda k: (rows[k].get("p", 1.0), k))
    highest = 0.0
    for index, key in enumerate(keys):
        raw = rows[key].get("p", 1.0)
        if not 0 <= raw <= 1:
            raise ValueError("Invalid p-value")
        highest = min(1.0, max(highest, (len(rows) - index) * raw))
        rows[key]["holm_p"] = highest
    return rows
