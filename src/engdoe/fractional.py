"""Fractional factorial designs 2^(k-p): construction from generators, the defining relation, the alias
structure, resolution, word-length pattern and minimum aberration, clear effects, fold-over, projection,
and descending-parity generator search.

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
    """2^(k-p) design from generators of the form 'D=AB' (or 'D=-AB' / 'D=+AB')."""
    if p < 0 or p >= k:
        raise ValueError("Require 0 <= p < k")
    if len(generators) != p:
        raise ValueError(f"Expected {p} generators, got {len(generators)}")
    if p == 0:
        X = full_factorial(k)
        return {
            "X": X,
            "k": k,
            "p": 0,
            "generators": [],
            "relation": {},
            "resolution": k + 1,
            "word_length_pattern": {},
            "aliases": alias_structure({}, k, 2),
        }

    base = full_factorial(k - p)
    cols = {chr(65 + j): base[:, j] for j in range(k - p)}
    words = []
    for g in generators:
        if "=" not in g:
            raise ValueError(f"Generator {g!r} must have the form 'D=AB'")
        lhs, rhs = g.replace(" ", "").upper().split("=", 1)
        sign = 1
        if rhs.startswith("-"):
            sign, rhs = -1, rhs[1:]
        elif rhs.startswith("+"):
            rhs = rhs[1:]
        if not lhs or not rhs or any(ch not in cols for ch in rhs):
            raise ValueError(f"Invalid generator {g!r}; RHS must use previously defined base factors")
        if lhs in cols:
            raise ValueError(f"Duplicate defined factor {lhs!r} in generators")
        cols[lhs] = sign * np.prod([cols[ch] for ch in rhs], axis=0)
        word = _word_product(lhs, "".join(sorted(set(rhs))))
        if len(word) < 3:
            raise ValueError(f"Generator {g!r} produces defining word {word!r} of length < 3 (aliased main effects)")
        words.append((word, sign))

    X = np.column_stack([cols[chr(65 + j)] for j in range(k)])
    relation = {}
    for r in range(1, len(words) + 1):
        for combo in itertools.combinations(words, r):
            w, s = "", 1
            for word, sign in combo:
                w = _word_product(w, word)
                s *= sign
            if not w:
                raise ValueError("Generators are algebraically dependent (defining word collapses to I)")
            relation[w] = s
    if len(relation) != (2**p - 1):
        raise ValueError("Generators are algebraically dependent")
    wlp = {}
    for w in relation:
        wlp[len(w)] = wlp.get(len(w), 0) + 1
    resolution = min(len(w) for w in relation)
    return {
        "X": X,
        "k": k,
        "p": p,
        "generators": list(generators),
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
                if a != e and 0 < len(a) <= k:
                    al.append(("+" if s > 0 else "-") + a)
            out[e] = sorted(al, key=lambda t: (len(t), t))
    return out


def clear_effects(d: dict) -> dict:
    """Identify main effects and two-factor interactions that are clear (not aliased with any main effect
    or two-factor interaction; Wu & Hamada 2021)."""
    clear_main = []
    clear_2fi = []
    for e, al in d["aliases"].items():
        low_order_aliases = [a for a in al if (len(a) - 1) <= 2]
        if not low_order_aliases:
            if len(e) == 1:
                clear_main.append(e)
            elif len(e) == 2:
                clear_2fi.append(e)
    return {"main_effects": clear_main, "two_factor": clear_2fi}


def alias_table(d: dict, max_len: int = 3) -> str:
    lines = []
    for e, al in d["aliases"].items():
        short = [a for a in al if len(a) - 1 <= max_len]
        lines.append(f"{e} = {' = '.join(short) if short else '(only higher-order aliases)'}")
    return "\n".join(lines)


def _factor_index(f: str, n_cols: int) -> int:
    s = str(f).strip().upper()
    if len(s) != 1 or not ("A" <= s <= "Z"):
        raise ValueError(f"Expected single factor letter A..Z, got {f!r}")
    col = ord(s) - 65
    if not (0 <= col < n_cols):
        raise ValueError(f"Factor {s!r} out of range for design with {n_cols} columns")
    return col


def fold_over(d: dict, factors=None) -> np.ndarray:
    """Full fold-over (reverse every sign) or a fold-over on chosen factors; stacked with the original
    design the result raises the resolution or de-aliases the chosen factors."""
    X = d["X"].copy()
    X2 = -X if factors is None else X.copy()
    if factors is not None:
        for f in factors:
            X2[:, _factor_index(f, X.shape[1])] *= -1
    return np.vstack([X, X2])


def projection(d: dict, factors) -> np.ndarray:
    """The design projected onto a subset of factors (a full factorial, possibly replicated, when the
    subset is below the resolution)."""
    cols = [_factor_index(f, d["X"].shape[1]) for f in factors]
    return d["X"][:, cols]


def search_generators(
    k: int,
    p: int,
    max_candidates: int = 2000,
    min_resolution: int = 3,
) -> list[dict]:
    """Enumerate generator sets from highest-order base words downward (so high-resolution designs are
    discovered first rather than starved by 2-letter combinations) and rank by resolution, then minimum
    aberration (Fries & Hunter 1980)."""
    q = k - p
    if p <= 0 or q < 2:
        return []
    base = [chr(65 + j) for j in range(q)]
    added = [chr(65 + j) for j in range(q, k)]
    min_rhs_len = max(2, min_resolution - 1)
    if min_rhs_len > q:
        return []

    # Enumerate candidate RHS words from longest downward; for even target resolution >= 4, prioritize
    # odd-length RHS words (which yield even-length defining words of length >= 4 whose pairwise products
    # also have even length >= 4!).
    all_words = []
    for r in range(q, min_rhs_len - 1, -1):
        all_words.extend("".join(c) for c in itertools.combinations(base, r))
    if min_resolution >= 4:
        odd_rhs = [w for w in all_words if len(w) % 2 == 1]
        even_rhs = [w for w in all_words if len(w) % 2 == 0]
        cands = odd_rhs + even_rhs
    else:
        cands = all_words

    if len(cands) < p:
        return []

    results = []
    seen = set()
    tested = 0
    cap = max(max_candidates * 4, 4000)
    for combo in itertools.combinations(cands, p):
        tested += 1
        if len(results) >= max_candidates or tested > cap:
            break
        gens = [f"{a}={w}" for a, w in zip(added, combo)]
        try:
            d = design(k, p, gens)
        except ValueError:
            continue
        if d["resolution"] < min_resolution:
            continue
        key = tuple(sorted(d["relation"]))
        if key in seen:
            continue
        seen.add(key)
        wlp = tuple(d["word_length_pattern"].get(L, 0) for L in range(3, k + 1))
        results.append({"generators": gens, "resolution": d["resolution"], "wlp": wlp})
    results.sort(key=lambda t: (-t["resolution"], t["wlp"]))
    return results


def runs_needed(k: int, resolution: int) -> int:
    """Smallest 2^(k-p) run size for which a regular fraction of the requested resolution exists."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if resolution <= 2:
        raise ValueError("resolution must be at least 3")
    for q in range(2, k + 1):
        p = k - q
        if p <= 0:
            return 2**k
        # Necessary combinatorial bounds before searching:
        # Resolution III requires k <= 2^q - 1; Resolution IV requires k <= 2^(q-1).
        if resolution >= 3 and k > (2**q - 1):
            continue
        if resolution >= 4 and k > (2 ** (q - 1)):
            continue
        best = search_generators(k, p, max_candidates=1000, min_resolution=resolution)
        if best and best[0]["resolution"] >= resolution:
            return 2**q
    return 2**k
