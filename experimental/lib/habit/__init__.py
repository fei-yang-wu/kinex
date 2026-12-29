"""Read and match guarded workflows, monitor innovations and run bounded steps.

The habit device owns writes. Matching never imports or executes a registered entry.
InnovationMonitor(mean, covariance, threshold=3.0).check(residual) returns None or
a Surprise. Use clearance_radius to set a threshold from measured clearance.
"""
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


def read_registry():
    """Read the workspace snapshot {revision, habits} inside exec, including all statuses."""
    workspace = os.environ.get("KINEX_WORKSPACE")
    if not workspace:
        raise RuntimeError("read habits inside exec with KINEX_WORKSPACE set")
    file = Path(workspace) / "habit" / "registry.json"
    try:
        state = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"revision": 0, "habits": []}
    if (not isinstance(state, dict) or type(state.get("revision")) is not int
            or state["revision"] < 0 or not isinstance(state.get("habits"), list)):
        raise ValueError(f"invalid habit registry: {file}")
    return state


def match_habits(*, domain=None, tags=(), available_capabilities=None, include_candidates=False):
    """List active matches, optionally including candidates. Require every tag and capability.

    Omitting available_capabilities skips that filter. An empty collection means no
    capabilities are available. Check applies_when and guards before running a match.
    """
    required = set(tags)
    available = None if available_capabilities is None else set(available_capabilities)
    statuses = ("active", "candidate") if include_candidates else ("active",)
    return [h for h in read_registry()["habits"] if h["status"] in statuses
            and (domain is None or h["domain"] == domain) and required.issubset(h["tags"])
            and (available is None or available.issuperset(h["required_capabilities"]))]


@dataclass(frozen=True)
class Surprise:
    """A guard's interruption reason and supporting measurements."""
    reason: str
    diagnostic: dict = field(default_factory=dict)


def clearance_radius(clearance_m, *, tau_min=0.70, tau_max=3.0, safe_m=0.25, open_m=0.80):
    """Interpolate a dimensionless Mahalanobis radius from signed clearance in metres.

    Unknown clearance (None) uses the minimum radius. Positive infinity means known
    empty space. The radius saturates below safe_m and above open_m.
    """
    if (not np.isfinite([tau_min, tau_max, safe_m, open_m]).all()
            or not 0 < tau_min <= tau_max or safe_m >= open_m):
        raise ValueError("invalid clearance or radius bounds")
    if clearance_m is None:
        return float(tau_min)
    if np.isnan(clearance_m):
        raise ValueError("invalid clearance")
    fraction = np.clip((clearance_m - safe_m) / (open_m - safe_m), 0, 1)
    return float(tau_min + (tau_max - tau_min) * fraction)


class InnovationMonitor:
    """Compare measured-minus-predicted residuals with a calibrated mean and full covariance."""

    def __init__(self, mean, covariance, threshold=3.0):
        self.mean = np.array(mean, dtype=float, copy=True)
        cov = np.asarray(covariance, dtype=float)
        n = self.mean.size
        if self.mean.ndim != 1 or not n or not np.isfinite(self.mean).all():
            raise ValueError("expected a finite mean vector")
        if (cov.shape != (n, n) or not np.isfinite(cov).all()
                or not np.allclose(cov, cov.T, atol=1e-12, rtol=1e-8)):
            raise ValueError("expected a finite symmetric covariance matching the mean")
        try:
            self._factor = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as error:
            raise ValueError("covariance must be positive definite") from error
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("expected a positive finite threshold")
        self.threshold = float(threshold)

    def check(self, residual):
        """Return a Surprise for invalid measurements or a radius strictly above the threshold."""
        value = np.asarray(residual, dtype=float)
        if value.shape != self.mean.shape:
            raise ValueError("residual shape does not match the calibrated mean")
        if not np.isfinite(value).all():
            return Surprise("invalid_measurement")
        white = np.linalg.solve(self._factor, value - self.mean)
        m2 = float(white @ white)
        if not np.isfinite(m2):
            return Surprise("invalid_distance")
        if m2 > self.threshold * self.threshold:
            return Surprise("outside_tube", {"m2": m2, "threshold": self.threshold, "residual": value.tolist()})
        return None


def run_guarded(step_fn, guard_fn, max_steps):
    """Call step_fn(zero_based_index) -> (done, result), then guard_fn(result) -> Surprise or None.

    A guard interruption takes precedence over completion. Exhausting the budget without
    explicit completion yields guard_timeout. Returns {status, steps, result, surprise}
    with the last result and a plain diagnostic dictionary or None. Callbacks are synchronous.
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    for index in range(max_steps):
        done, result = step_fn(index)
        if not isinstance(done, (bool, np.bool_)):
            raise TypeError("step_fn must return (boolean, result)")
        surprise = guard_fn(result)
        if surprise is not None and not isinstance(surprise, Surprise):
            raise TypeError("guard_fn must return a Surprise or None")
        if surprise is not None or done:
            break
    else:
        surprise = Surprise("guard_timeout", {"max_steps": max_steps})
    return {"status": "surprise" if surprise else "done", "steps": index + 1, "result": result,
            "surprise": asdict(surprise) if surprise else None}
