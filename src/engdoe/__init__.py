"""engdoe: Design of Experiments from scratch in pure NumPy.

special        normal, t, F, chi-square, noncentral t and F, and studentized-range distribution functions
factorial      2^k designs, effects, Yates, Lenth, half-normal plots, centre points, blocking by confounding
fractional     2^(k-p) designs, defining relations, aliases, resolution, minimum aberration, fold-over
screening      Plackett-Burman, definitive screening designs, Morris elementary effects, alias matrices
rsm            central composite and Box-Behnken designs, second-order models, canonical and ridge analysis
optimal        D-, A-, I-, G-criteria, coordinate exchange, efficiencies, augmentation
mixture        simplex designs, Scheffe models, extreme vertices, Piepel face centroids, pseudo-components, Cox traces
blocking       randomised blocks, Latin and Graeco-Latin squares, BIBD and intra-block ANOVA, split-plot ANOVA
anova          fixed, random and mixed models, EMS, Satterthwaite df, nested designs, multiple comparisons
power          power and sample size for effects and the ANOVA F test, OC curves
robustdesign   Taguchi orthogonal arrays, crossed arrays, SN ratios, dual/combined response models, transmitted variance
sequential     steepest ascent, EVOP, and a budgeted screen-climb-RSM strategy
spacefilling   Latin hypercubes, Sobol, Halton, and Warnock L2-star discrepancy
analysis       heredity-respecting selection, Box-Meyer posteriors, PRESS/Cook diagnostics, miscoded runs
linmod         rank-checked least-squares fitter, lack-of-fit/pure-error ANOVA, PRESS, AICc, polynomials
models         published reference experiments (Box-Hunter-Hunter, Montgomery) and synthetic simulators
datasets       bundled synthetic course CSV logs with documented engineering faults
plotting       optional Matplotlib publication styling (Josey et al. 2024 Nature palette; lazy-loaded)
"""

from __future__ import annotations

import importlib

from . import (
    analysis,
    anova,
    blocking,
    datasets,
    factorial,
    fractional,
    linmod,
    mixture,
    models,
    optimal,
    power,
    robustdesign,
    rsm,
    screening,
    sequential,
    spacefilling,
    special,
)

__version__ = "1.0.0"
__all__ = [
    "__version__",
    "analysis",
    "anova",
    "blocking",
    "datasets",
    "factorial",
    "fractional",
    "linmod",
    "mixture",
    "models",
    "optimal",
    "plotting",
    "power",
    "robustdesign",
    "rsm",
    "screening",
    "sequential",
    "spacefilling",
    "special",
]


def __getattr__(name: str):
    if name == "plotting":
        mod = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
