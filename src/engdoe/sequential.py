"""Sequential experimentation: the path of steepest ascent with its stopping rule, evolutionary operation
(EVOP) cycles with their running effect estimates, and a simple sequential strategy that screens, climbs
and then fits a second-order model under a run budget (used by the project notebook).

>>> import numpy as np
>>> from engdoe import sequential as sq
>>> path = sq.steepest_ascent_path(np.array([2.0, 1.0]), step=1.0)
>>> path[2].tolist()
[2.0, 1.0]
"""

from __future__ import annotations

import numpy as np

from . import linmod
from .factorial import effects, full_factorial


def steepest_ascent_path(
    coef, step: float = 1.0, n_steps: int = 10, base=None, ref_index: int | None = None
) -> np.ndarray:
    """Points along the gradient of a first-order model, moving `step` coded units in the largest
    coefficient (or in factor ref_index) per step."""
    b = np.asarray(coef, float)
    j = int(np.argmax(np.abs(b))) if ref_index is None else ref_index
    d = b / abs(b[j]) * step
    base = np.zeros(len(b)) if base is None else np.asarray(base, float)
    return np.array([base + i * d for i in range(n_steps + 1)])


def climb(objective, coef, step: float = 1.0, max_steps: int = 20, base=None, rng=None) -> dict:
    """Follow the path until the (noisy) response stops improving: stop after the first decrease."""
    path = steepest_ascent_path(coef, step, max_steps, base)
    ys = []
    for i, x in enumerate(path):
        ys.append(float(objective(x) if rng is None else objective(x, rng)))
        if i >= 2 and ys[-1] < ys[-2]:
            break
    k = int(np.argmax(ys))
    return {"path": path[: len(ys)], "responses": np.array(ys), "best_index": k, "best": path[k]}


def evop_cycle(objective, center, half_width, rng, n_cycles: int = 3, k: int | None = None) -> dict:
    """EVOP: a 2^k factorial around the current operating point plus the centre, run cycle after cycle;
    effects and their standard errors are updated each cycle from the accumulated data."""
    center = np.asarray(center, float)
    k = len(center) if k is None else k
    X = np.vstack([full_factorial(k), np.zeros((1, k))])
    results = []
    Y = []
    for c in range(n_cycles):
        y = np.array([objective(center + half_width * x, rng) for x in X])
        Y.append(y)
        Ym = np.mean(Y, axis=0)
        e = effects(X[:-1], Ym[:-1])
        if c >= 1:
            s2 = float(np.mean(np.var(Y, axis=0, ddof=1)))
            se = 2 * np.sqrt(s2 / (2**k * (c + 1)))
        else:
            s2, se = float("nan"), float("nan")
        results.append(
            {
                "cycle": c + 1,
                "effects": e["effects"][1 : k + 1],
                "se_effect": se,
                "s2": s2,
                "center_vs_corners": float(Ym[-1] - Ym[:-1].mean()),
            }
        )
    return {"X": X, "Y": np.array(Y), "cycles": results}


def budgeted_strategy(objective, k: int, bounds, budget: int, rng, screen_fraction=None, n_center: int = 3) -> dict:
    """Screen (fractional or full factorial with centre points), climb along the steepest ascent, then fit a
    central composite design around the best point - stopping when the run budget is spent. Returns the
    sequence of designs, responses and the final second-order fit."""
    from . import rsm

    lo, hi = np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float)
    center, half = (lo + hi) / 2, (hi - lo) / 4
    log = []
    runs = 0

    def run(Xc, tag):
        nonlocal runs
        Xn = center + half * Xc
        y = np.array([objective(x, rng) for x in Xn])
        runs += len(y)
        log.append({"stage": tag, "X_coded": Xc, "X": Xn, "y": y, "center": center.copy(), "half": half.copy()})
        return y

    F = full_factorial(k) if screen_fraction is None else np.asarray(screen_fraction, float)
    Xs = np.vstack([F, np.zeros((n_center, k))])
    y = run(Xs, "screen")
    r1 = linmod.fit(np.column_stack([np.ones(len(Xs)), Xs]), y)
    coef = r1["coef"][1:]
    while runs + 1 <= budget * 0.6:
        path = steepest_ascent_path(coef, 1.0, 1, np.zeros(k))[1]
        yp = run(path[None, :], "climb")
        if (
            log[-1]["stage"] == "climb"
            and len([g for g in log if g["stage"] == "climb"]) >= 2
            and yp[0] < log[-2]["y"][0]
        ):
            center = log[-2]["X"][0]
            break
        center = center + half * path
    ccd = rsm.central_composite(k, "rotatable", n_center)
    remaining = budget - runs
    Xc = ccd["X"][:remaining] if remaining < len(ccd["X"]) else ccd["X"]
    y = run(Xc, "rsm")
    fit2 = rsm.second_order_fit(Xc, y) if len(Xc) > (k + 1) * (k + 2) // 2 else None
    return {"log": log, "runs": runs, "fit": fit2, "center": center, "half": half}
