"""Blocked and restricted-randomisation designs: randomised complete blocks, Latin and Graeco-Latin
squares, balanced incomplete blocks, split-plot designs with their two error strata, and randomisation
helpers.

>>> from engdoe import blocking as bl
>>> bl.latin_square(4).tolist()[0]
[0, 1, 2, 3]
"""

from __future__ import annotations

import itertools

import numpy as np

from . import anova as an


def randomized_block(treatments: int, blocks: int, rng=None) -> np.ndarray:
    """Run order for an RCBD: every treatment once in every block, treatments randomised within blocks.
    Returns (block, treatment) rows in run order."""
    rng = rng if rng is not None else np.random.default_rng(0)
    rows = []
    for b in range(blocks):
        for t in rng.permutation(treatments):
            rows.append((b, int(t)))
    return np.array(rows)


def latin_square(n: int, rng=None) -> np.ndarray:
    """A Latin square (cyclic, with rows and columns permuted when rng is given)."""
    L = np.array([[(i + j) % n for j in range(n)] for i in range(n)])
    if rng is not None:
        L = L[rng.permutation(n)][:, rng.permutation(n)]
        relabel = rng.permutation(n)
        L = relabel[L]
    return L


def graeco_latin_square(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Two orthogonal Latin squares of odd order n (and n = 4 by a known pair)."""
    if n == 4:
        A = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
        B = np.array([[0, 1, 2, 3], [2, 3, 0, 1], [3, 2, 1, 0], [1, 0, 3, 2]])
        return A, B
    if n % 2 == 0 or n == 1:
        raise ValueError("construction available for odd n and n = 4")
    A = np.array([[(i + j) % n for j in range(n)] for i in range(n)])
    B = np.array([[(2 * i + j) % n for j in range(n)] for i in range(n)])
    return A, B


def is_orthogonal_pair(A, B) -> bool:
    pairs = set(zip(np.asarray(A).ravel().tolist(), np.asarray(B).ravel().tolist()))
    return len(pairs) == np.asarray(A).size


def balanced_incomplete_block(t: int, k: int) -> dict:
    """BIBD with t treatments in blocks of size k, all C(t, k) combinations as blocks (unreduced BIBD);
    returns the design and its parameters (b, r, lambda)."""
    blocks = list(itertools.combinations(range(t), k))
    b = len(blocks)
    r = b * k // t
    lam = r * (k - 1) // (t - 1)
    return {"blocks": np.array(blocks), "t": t, "k": k, "b": b, "r": r, "lambda": lam, "efficiency": lam * t / (r * k)}


def split_plot(whole_levels: int, sub_levels: int, replicates: int, rng=None) -> np.ndarray:
    """Split-plot layout: in each replicate the whole-plot factor is randomised over whole plots, and the
    subplot factor randomised within each whole plot. Rows (replicate, whole plot level, subplot level)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    rows = []
    for rep in range(replicates):
        for w in rng.permutation(whole_levels):
            for s in rng.permutation(sub_levels):
                rows.append((rep, int(w), int(s)))
    return np.array(rows)


def split_plot_anova(y, rep, whole, sub) -> dict:
    """Split-plot ANOVA: the whole-plot factor is tested against the whole-plot error (replicate x whole),
    the subplot factor and the interaction against the subplot error."""
    y, rep, whole, sub = (np.asarray(v) for v in (y, rep, whole, sub))
    n = len(y)
    gm = y.mean()
    tot = float(np.sum((y - gm) ** 2))

    def ss(factors):
        key = list(zip(*[np.asarray(f) for f in factors]))
        labels = np.array([hash(k) for k in key])
        return float(sum(len(y[labels == lv]) * (y[labels == lv].mean() - gm) ** 2 for lv in np.unique(labels)))

    r_, a_, b_ = len(np.unique(rep)), len(np.unique(whole)), len(np.unique(sub))
    ss_rep, ss_a, ss_b = ss([rep]), ss([whole]), ss([sub])
    ss_ra = ss([rep, whole]) - ss_rep - ss_a
    ss_ab = ss([whole, sub]) - ss_a - ss_b
    ss_sub_err = tot - ss_rep - ss_a - ss_ra - ss_b - ss_ab
    rows = [
        ("replicate", r_ - 1, ss_rep),
        ("whole-plot factor", a_ - 1, ss_a),
        ("whole-plot error", (r_ - 1) * (a_ - 1), ss_ra),
        ("subplot factor", b_ - 1, ss_b),
        ("whole x sub", (a_ - 1) * (b_ - 1), ss_ab),
        ("subplot error", a_ * (r_ - 1) * (b_ - 1), ss_sub_err),
        ("total", n - 1, tot),
    ]
    ms = {nm: s / df for nm, df, s in rows if df > 0}
    tests = {
        "whole-plot factor": an.f_test(ms["whole-plot factor"], ms["whole-plot error"], a_ - 1, (r_ - 1) * (a_ - 1)),
        "subplot factor": an.f_test(ms["subplot factor"], ms["subplot error"], b_ - 1, a_ * (r_ - 1) * (b_ - 1)),
        "whole x sub": an.f_test(ms["whole x sub"], ms["subplot error"], (a_ - 1) * (b_ - 1), a_ * (r_ - 1) * (b_ - 1)),
    }
    wrong = an.f_test(ms["whole-plot factor"], ms["subplot error"], a_ - 1, a_ * (r_ - 1) * (b_ - 1))
    return {"rows": rows, "tests": tests, "wrong_whole_plot_test": wrong}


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
