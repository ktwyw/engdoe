"""Bundled course data (see tools/make_course_data.py for how each file was generated and its documented faults).

>>> from engdoe import datasets
>>> len(datasets.available())
7
"""

from __future__ import annotations

from importlib import resources

INFO = {
    "reactor_2k4.csv": "2^4 factorial with centre runs on a batch reactor; one run executed with temperature at the wrong level (notebooks 01, 11).",
    "screening_2k7_3.csv": "2^(7-3) screening design with centre runs on a coating line; an aliased interaction (notebooks 05-06).",
    "viscosity_ccd.csv": "Rotatable CCD on polymer viscosity; a saddle surface (notebooks 07-10).",
    "oven_splitplot.csv": "Split-plot oven experiment (notebook 14).",
    "coating_mixture.csv": "Constrained three-component mixture; one blend sums to 0.98 (notebook 15).",
    "robust_taguchi.csv": "Crossed inner x outer array on a machining process (notebook 16).",
    "simulator_lhs.csv": "Maximin Latin hypercube over a 5-input simulator (notebook 18).",
}


def path(name: str):
    if name not in INFO:
        raise KeyError(f"Unknown dataset {name!r}. Available: {', '.join(sorted(INFO))}")
    return resources.files("engdoe.data") / name


def available() -> list[str]:
    return sorted(INFO)


def describe(name: str) -> str:
    return INFO[name]
