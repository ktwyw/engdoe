"""Sequential experimentation: the path of steepest ascent with its stopping rule, evolutionary operation
(EVOP) cycles with their running effect estimates, and a sequential screen-climb-RSM strategy under a strict
run budget using D-optimal second-order selection whenever remaining budget is smaller than a full CCD.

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
    base_pt = np.zeros(len(b)) if base is None else np.asarray(base, float)
    if np.all(b == 0.0):
        return np.tile(base_pt, (n_steps + 1, 1))
    j = int(np.argmax(np.abs(b))) if ref_index is None else ref_index
    if abs(float(b[j])) == 0.0:
        raise ValueError(f"Reference factor index {j} has zero slope; choose a non-zero factor")
    d = b / abs(float(b[j])) * step
    return np.array([base_pt + i * d for i in range(n_steps + 1)])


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
            se = 2.0 * np.sqrt(s2 / (2**k * (c + 1)))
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
    """Screen (fractional or full factorial with centre points), climb along steepest ascent, then fit a
    second-order design around the best point while never exceeding `budget` runs. When the remaining budget
    cannot afford a full CCD, constructs a full-rank D-optimal second-order design of size `remaining`."""
    from . import optimal, rsm

    if budget < 1:
        raise ValueError("budget must be at least 1")
    lo, hi = np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float)
    center, half = (lo + hi) / 2.0, (hi - lo) / 4.0
    log = []
    runs = 0

    def run(Xc, tag):
        nonlocal runs
        Xn = np.clip(center + half * Xc, lo, hi)
        y = np.array([objective(x, rng) for x in Xn])
        runs += len(y)
        log.append({"stage": tag, "X_coded": Xc, "X": Xn, "y": y, "center": center.copy(), "half": half.copy()})
        return y

    F = full_factorial(k) if screen_fraction is None else np.asarray(screen_fraction, float)
    Xs = np.vstack([F, np.zeros((n_center, k))])
    if len(Xs) >= budget:
        t1 = linmod.polynomial_terms(k, 1)
        if budget >= len(t1):
            Xs_sub = optimal.coordinate_exchange(t1, budget, [(-1.0, 1.0)] * k, levels=3, n_starts=4, rng=rng)["X"]
        else:
            Xs_sub = Xs[:budget]
        run(Xs_sub, "screen")
        return {"log": log, "runs": runs, "fit": None, "center": center, "half": half}

    y = run(Xs, "screen")
    r1 = linmod.fit(np.column_stack([np.ones(len(Xs)), Xs]), y)
    coef = r1["coef"][1:]

    if np.any(np.abs(coef) > 0.0):
        while runs + 1 <= int(budget * 0.6):
            step_vec = steepest_ascent_path(coef, 1.0, 1, np.zeros(k))[1]
            yp = run(step_vec[None, :], "climb")
            climb_logs = [g for g in log if g["stage"] == "climb"]
            if len(climb_logs) >= 2 and yp[0] < climb_logs[-2]["y"][0]:
                center = climb_logs[-2]["X"][0].copy()
                break
            center = np.clip(center + half * step_vec, lo + 0.1 * half, hi - 0.1 * half)

    remaining = budget - runs
    if remaining <= 0:
        return {"log": log, "runs": runs, "fit": None, "center": center, "half": half}

    ccd = rsm.central_composite(k, "rotatable", n_center)
    p2 = (k + 1) * (k + 2) // 2
    terms2 = linmod.polynomial_terms(k, 2)
    if remaining >= len(ccd["X"]):
        Xc = ccd["X"]
    elif remaining >= p2:
        Xc = optimal.coordinate_exchange(terms2, remaining, [(-1.0, 1.0)] * k, levels=5, n_starts=6, rng=rng)["X"]
    else:
        Xc = ccd["X"][:remaining]

    y2 = run(Xc, "rsm")
    fit2 = None
    if len(Xc) >= p2:
        M2 = linmod.polynomial_matrix(Xc, terms2)
        if np.linalg.matrix_rank(M2) == p2:
            fit2 = rsm.second_order_fit(Xc, y2)
    return {"log": log, "runs": runs, "fit": fit2, "center": center, "half": half}
