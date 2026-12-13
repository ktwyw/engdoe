"""Blocked and restricted-randomisation designs: randomised complete blocks, Latin and Graeco-Latin
squares, balanced incomplete block designs (BIBD) with intra-block adjusted treatment ANOVA, split-plot
designs with their two error strata, and randomisation helpers.

>>> from engdoe import blocking as bl
>>> bl.latin_square(4).tolist()[0]
[0, 1, 2, 3]
"""

from __future__ import annotations

import itertools

import numpy as np

from . import anova as an

_REDUCED_BIBDS: dict[tuple[int, int], tuple[tuple[int, ...], ...]] = {
    (7, 3): ((0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 0), (5, 6, 1), (6, 0, 2)),
    (7, 4): ((2, 4, 5, 6), (3, 5, 6, 0), (4, 6, 0, 1), (5, 0, 1, 2), (6, 1, 2, 3), (0, 2, 3, 4), (1, 3, 4, 5)),
    (6, 3): (
        (0, 1, 2),
        (0, 1, 3),
        (0, 2, 4),
        (0, 3, 5),
        (0, 4, 5),
        (1, 2, 5),
        (1, 3, 4),
        (1, 4, 5),
        (2, 3, 4),
        (2, 3, 5),
    ),
    (9, 3): (
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (1, 5, 6),
        (2, 3, 7),
        (0, 5, 7),
        (1, 3, 8),
        (2, 4, 6),
    ),
}


def randomized_block(treatments: int, blocks: int, rng=None) -> np.ndarray:
    """Run order for an RCBD: every treatment once in every block, treatments randomised within blocks.
    Returns (block, treatment) rows in run order."""
    if treatments < 2 or blocks < 1:
        raise ValueError("Require treatments >= 2 and blocks >= 1")
    rng = rng if rng is not None else np.random.default_rng(0)
    rows = []
    for b in range(blocks):
        for t in rng.permutation(treatments):
            rows.append((b, int(t)))
    return np.array(rows)


def latin_square(n: int, rng=None) -> np.ndarray:
    """A Latin square (cyclic, with rows, columns, and symbols permuted when rng is given)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    L = np.array([[(i + j) % n for j in range(n)] for i in range(n)])
    if rng is not None:
        L = L[rng.permutation(n)][:, rng.permutation(n)]
        relabel = rng.permutation(n)
        L = relabel[L]
    return L


def graeco_latin_square(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Two orthogonal Latin squares of odd order n (and n = 4 by a known pair over GF(4))."""
    if n == 4:
        A = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
        B = np.array([[0, 1, 2, 3], [2, 3, 0, 1], [3, 2, 1, 0], [1, 0, 3, 2]])
        return A, B
    if n % 2 == 0 or n < 3:
        raise ValueError("construction available for odd n >= 3 and n = 4")
    A = np.array([[(i + j) % n for j in range(n)] for i in range(n)])
    B = np.array([[(2 * i + j) % n for j in range(n)] for i in range(n)])
    return A, B


def is_orthogonal_pair(A, B) -> bool:
    pairs = set(zip(np.asarray(A).ravel().tolist(), np.asarray(B).ravel().tolist()))
    return len(pairs) == np.asarray(A).size


def balanced_incomplete_block(t: int, k: int, reduced: bool = False) -> dict:
    """BIBD with t treatments in blocks of size k (< t). By default constructs the unreduced C(t, k)-block
    design; pass `reduced=True` to use smaller catalogued projective/affine BIBDs when available (such as
    the 7-block Fano plane for t = 7, k = 3)."""
    if not (2 <= k < t):
        raise ValueError("BIBD requires 2 <= k < t")
    if reduced and (t, k) in _REDUCED_BIBDS:
        blocks = np.array(_REDUCED_BIBDS[(t, k)], int)
    else:
        blocks = np.array(list(itertools.combinations(range(t), k)), int)
    b = len(blocks)
    r = (b * k) // t
    lam = (r * (k - 1)) // (t - 1)
    return {
        "blocks": blocks,
        "t": t,
        "k": k,
        "b": b,
        "r": r,
        "lambda": lam,
        "efficiency": (lam * t) / (r * k),
    }


def bibd_anova(y, block_ids, treatment_ids) -> dict:
    """Intra-block ANOVA and adjusted treatment effects for a Balanced Incomplete Block Design
    (Montgomery, Design and Analysis of Experiments, Sec. 4.4)."""
    y = np.asarray(y, float)
    blk = np.asarray(block_ids)
    trt = np.asarray(treatment_ids)
    N = len(y)
    if len(blk) != N or len(trt) != N:
        raise ValueError("y, block_ids, and treatment_ids must have equal length")

    b_lv, blk_idx = np.unique(blk, return_inverse=True)
    t_lv, trt_idx = np.unique(trt, return_inverse=True)
    b, t = len(b_lv), len(t_lv)
    k_counts = np.bincount(blk_idx)
    r_counts = np.bincount(trt_idx)
    if not (np.all(k_counts == k_counts[0]) and np.all(r_counts == r_counts[0])):
        raise ValueError("BIBD requires constant block size k and constant replication r")
    k = int(k_counts[0])
    r = int(r_counts[0])
    if k >= t:
        raise ValueError("BIBD requires incomplete blocks k < t")

    # Incidence matrix N_inc (t x b)
    N_inc = np.zeros((t, b), int)
    for bi, ti in zip(blk_idx, trt_idx):
        N_inc[ti, bi] += 1
    if np.any(N_inc > 1):
        raise ValueError("BIBD treatments may appear at most once per block")
    concurrence = N_inc @ N_inc.T
    off_diag = concurrence[~np.eye(t, dtype=bool)]
    if not np.all(off_diag == off_diag[0]):
        raise ValueError("Design is not balanced: pairwise concurrences lambda are not equal")
    lam = int(off_diag[0])

    gm = float(y.mean())
    ss_total = float(np.sum((y - gm) ** 2))
    B_sums = np.array([float(y[blk_idx == j].sum()) for j in range(b)])
    T_sums = np.array([float(y[trt_idx == i].sum()) for i in range(t)])
    ss_blocks_unadj = float(np.sum(B_sums**2) / k - (y.sum() ** 2) / N)

    # Adjusted treatment totals Q_i = y_{i.} - (1/k) sum_{j=1}^b n_{ij} B_{.j}
    Q = T_sums - (N_inc @ B_sums) / k
    ss_trt_adj = float(k * np.sum(Q**2) / (lam * t))
    ss_error = max(0.0, ss_total - ss_blocks_unadj - ss_trt_adj)
    df_trt = t - 1
    df_blk = b - 1
    df_err = N - t - b + 1
    if df_err <= 0:
        raise ValueError("Insufficient residual degrees of freedom in BIBD")
    ms_trt = ss_trt_adj / df_trt
    ms_err = ss_error / df_err
    tau_hat = (k / (lam * t)) * Q
    return {
        "ss_treatment_adj": ss_trt_adj,
        "ss_blocks_unadj": ss_blocks_unadj,
        "ss_error": ss_error,
        "ss_total": ss_total,
        "df_treatment": df_trt,
        "df_blocks": df_blk,
        "df_error": df_err,
        "ms_treatment_adj": ms_trt,
        "ms_error": ms_err,
        "Q": Q,
        "adjusted_effects": tau_hat,
        "adjusted_means": gm + tau_hat,
        "efficiency": (lam * t) / (r * k),
        **an.f_test(ms_trt, ms_err, df_trt, df_err),
    }


def split_plot(whole_levels: int, sub_levels: int, replicates: int, rng=None) -> np.ndarray:
    """Split-plot layout: in each replicate the whole-plot factor is randomised over whole plots, and the
    subplot factor randomised within each whole plot. Rows (replicate, whole plot level, subplot level)."""
    if whole_levels < 2 or sub_levels < 2 or replicates < 2:
        raise ValueError("split_plot requires whole_levels >= 2, sub_levels >= 2, and replicates >= 2")
    rng = rng if rng is not None else np.random.default_rng(0)
    rows = []
    for rep in range(replicates):
        for w in rng.permutation(whole_levels):
            for s in rng.permutation(sub_levels):
                rows.append((rep, int(w), int(s)))
    return np.array(rows)


def split_plot_anova(y, rep, whole, sub) -> dict:
    """Balanced split-plot ANOVA: the whole-plot factor is tested against the whole-plot error
    (replicate x whole), and the subplot factor and interaction are tested against the subplot error."""
    y = np.asarray(y, float)
    rep_arr, whole_arr, sub_arr = np.asarray(rep), np.asarray(whole), np.asarray(sub)
    n = len(y)
    if not (len(rep_arr) == n and len(whole_arr) == n and len(sub_arr) == n):
        raise ValueError("y, rep, whole, and sub must have the same length")

    _, rep_i = np.unique(rep_arr, return_inverse=True)
    _, whole_i = np.unique(whole_arr, return_inverse=True)
    _, sub_i = np.unique(sub_arr, return_inverse=True)
    r_, a_, b_ = int(rep_i.max() + 1), int(whole_i.max() + 1), int(sub_i.max() + 1)
    if r_ < 2:
        raise ValueError("split_plot_anova requires at least 2 replicates to estimate whole-plot error")
    if a_ < 2 or b_ < 2:
        raise ValueError("split_plot_anova requires at least 2 levels for both whole-plot and subplot factors")

    cells = np.column_stack([rep_i, whole_i, sub_i])
    uniq_cells, counts = np.unique(cells, axis=0, return_counts=True)
    if len(uniq_cells) != r_ * a_ * b_ or not np.all(counts == 1):
        raise ValueError("split_plot_anova requires a balanced split-plot layout with one observation per cell")

    gm = float(y.mean())
    tot = float(np.sum((y - gm) ** 2))

    def ss(cols: list[np.ndarray]) -> float:
        mat = np.column_stack(cols)
        _, inv = np.unique(mat, axis=0, return_inverse=True)
        total = 0.0
        for lv in range(int(inv.max()) + 1):
            yy = y[inv == lv]
            total += len(yy) * float((yy.mean() - gm) ** 2)
        return total

    ss_rep, ss_a, ss_b = ss([rep_i]), ss([whole_i]), ss([sub_i])
    ss_ra = max(0.0, ss([rep_i, whole_i]) - ss_rep - ss_a)
    ss_ab = max(0.0, ss([whole_i, sub_i]) - ss_a - ss_b)
    ss_sub_err = max(0.0, tot - ss_rep - ss_a - ss_ra - ss_b - ss_ab)
    rows = [
        ("replicate", r_ - 1, ss_rep),
        ("whole-plot factor", a_ - 1, ss_a),
        ("whole-plot error", (r_ - 1) * (a_ - 1), ss_ra),
        ("subplot factor", b_ - 1, ss_b),
        ("whole x sub", (a_ - 1) * (b_ - 1), ss_ab),
        ("subplot error", a_ * (r_ - 1) * (b_ - 1), ss_sub_err),
        ("total", n - 1, tot),
    ]
    ms = {nm: s / df for nm, df, s in rows if df > 0 and nm != "total"}
    tests = {
        "whole-plot factor": an.f_test(ms["whole-plot factor"], ms["whole-plot error"], a_ - 1, (r_ - 1) * (a_ - 1)),
        "subplot factor": an.f_test(ms["subplot factor"], ms["subplot error"], b_ - 1, a_ * (r_ - 1) * (b_ - 1)),
        "whole x sub": an.f_test(
            ms["whole x sub"], ms["subplot error"], (a_ - 1) * (b_ - 1), a_ * (r_ - 1) * (b_ - 1)
        ),
    }
    df_pooled = (r_ - 1) * (a_ - 1) + a_ * (r_ - 1) * (b_ - 1)
    ms_sub = ms["subplot error"]
    wrong = an.f_test(ms["whole-plot factor"], ms_sub, a_ - 1, a_ * (r_ - 1) * (b_ - 1))
    sigma2_sub = ms_sub
    sigma2_wp = max(0.0, (ms["whole-plot error"] - ms_sub) / b_)
    return {
        "rows": rows,
        "ms": ms,
        "tests": tests,
        "wrong_whole_plot_test": wrong,
        "df_pooled_error": df_pooled,
        "variance_components": {"whole_plot": sigma2_wp, "subplot": sigma2_sub},
    }


def run_order(n: int, rng=None) -> np.ndarray:
    rng = rng if rng is not None else np.random.default_rng(0)
    return rng.permutation(n)


def anova_table(a: dict) -> str:
    lines = [f"{'source':<20}{'df':>5}{'SS':>14}{'MS':>14}{'F':>10}{'p':>10}"]
    for nm, df, s in a["rows"]:
        t = a["tests"].get(nm)
        ms = f"{s / df:>14.5g}" if df > 0 and nm != "total" else f"{'':>14}"
        ft = f"{t['F']:>10.3f}{t['p']:>10.4f}" if t else ""
        lines.append(f"{nm:<20}{df:>5}{s:>14.5g}{ms}{ft}")
    return "\n".join(lines)
