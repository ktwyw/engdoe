"""Fractional factorial designs 2^(k-p): construction from generators, the defining relation, the alias
structure, resolution, word-length pattern and minimum aberration, fold-over, projection, and a search for
good generators.

>>> from engdoe import fractional as fr
>>> d = fr.design(5, 2, ["D=AB", "E=AC"])
>>> d["resolution"], len(d["X"])
(3, 8)
"""

from __future__ import annotations

import itertools

import numpy as np

from .factorial import full_factorial


def _word_product(a: str, b: str) -> str:
    """Multiply two words mod 2 (letters cancel in pairs)."""
    s = set(a) ^ set(b)
    return "".join(sorted(s))


def design(k: int, p: int, generators: list[str]) -> dict:
    """2^(k-p) design from generators of the form 'D=AB'. Returns the +-1 matrix (standard order of the
    base factors), the defining relation, resolution, word-length pattern and the aliases of every effect
    up to second order."""
    base = full_factorial(k - p)
    cols = {chr(65 + j): base[:, j] for j in range(k - p)}
    words = []
    for g in generators:
        lhs, rhs = g.replace(" ", "").split("=")
        sign = 1
        if rhs.startswith("-"):
            sign, rhs = -1, rhs[1:]
        cols[lhs] = sign * np.prod([cols[ch] for ch in rhs], axis=0)
        words.append(("".join(sorted(lhs + rhs)), sign))
    X = np.column_stack([cols[chr(65 + j)] for j in range(k)])
    # defining relation: all products of the generator words
    relation = {}
    for r in range(1, len(words) + 1):
        for combo in itertools.combinations(words, r):
            w, s = "", 1
            for word, sign in combo:
                w = _word_product(w, word)
                s *= sign
            relation[w] = s
    wlp = {}
    for w in relation:
        wlp[len(w)] = wlp.get(len(w), 0) + 1
    resolution = min(len(w) for w in relation)
    return {
        "X": X,
        "k": k,
        "p": p,
        "generators": generators,
        "relation": relation,
        "resolution": resolution,
        "word_length_pattern": wlp,
        "aliases": alias_structure(relation, k, 2),
    }


def alias_structure(relation: dict, k: int, max_order: int = 2) -> dict:
    """For every effect up to max_order, the list of effects aliased with it (with signs)."""
    letters = [chr(65 + j) for j in range(k)]
    out = {}
    for order in range(1, max_order + 1):
        for combo in itertools.combinations(letters, order):
            e = "".join(combo)
            al = []
            for w, s in relation.items():
                a = _word_product(e, w)
                if a != e and len(a) <= k:
                    al.append(("+" if s > 0 else "-") + a)
            out[e] = sorted(al, key=lambda t: (len(t), t))
    return out


def alias_table(d: dict, max_len: int = 3) -> str:
    lines = []
    for e, al in d["aliases"].items():
        short = [a for a in al if len(a) - 1 <= max_len]
        lines.append(f"{e} = {' = '.join(short) if short else '(only higher-order aliases)'}")
    return "\n".join(lines)


def fold_over(d: dict, factors=None) -> np.ndarray:
    """Full fold-over (reverse every sign) or a fold-over on chosen factors; stacked with the original
    design the result raises the resolution or de-aliases the chosen factors."""
    X = d["X"].copy()
    X2 = -X if factors is None else X.copy()
    if factors is not None:
        for f in factors:
            X2[:, ord(f) - 65] *= -1
    return np.vstack([X, X2])


def projection(d: dict, factors) -> np.ndarray:
    """The design projected onto a subset of factors (a full factorial, possibly replicated, when the
    subset is below the resolution)."""
    cols = [ord(f) - 65 for f in factors]
    return d["X"][:, cols]


def search_generators(k: int, p: int, max_candidates: int = 2000) -> list[dict]:
    """Enumerate generator sets (each added factor equal to a product of base factors of length >= 2) and
    rank by resolution, then minimum aberration (fewest shortest words)."""
    base = [chr(65 + j) for j in range(k - p)]
    added = [chr(65 + j) for j in range(k - p, k)]
    cands = []
    for r in range(2, k - p + 1):
        cands += ["".join(c) for c in itertools.combinations(base, r)]
    results = []
    seen = set()
    for combo in itertools.combinations(cands, p):
        if len(results) >= max_candidates:
            break
        gens = [f"{a}={w}" for a, w in zip(added, combo)]
        d = design(k, p, gens)
        key = tuple(sorted(d["relation"]))
        if key in seen:
            continue
        seen.add(key)
        wlp = tuple(d["word_length_pattern"].get(L, 0) for L in range(3, k + 1))
        results.append({"generators": gens, "resolution": d["resolution"], "wlp": wlp})
    results.sort(key=lambda t: (-t["resolution"], t["wlp"]))
    return results


def runs_needed(k: int, resolution: int) -> int:
    """Smallest 2^(k-p) run size for which a design of the given resolution exists (by search)."""
    for q in range(2, k + 1):
        p = k - q
        if p <= 0:
            return 2**k
        best = search_generators(k, p, 500)
        if best and best[0]["resolution"] >= resolution:
            return 2**q
    return 2**k
