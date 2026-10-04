"""engdoe: design of experiments from scratch.

special        t, F, chi-square, noncentral t and F, studentized range
factorial      2^k designs, effects, Yates, Lenth, half-normal plots, centre points, blocking by confounding
fractional     2^(k-p) designs, defining relations, aliases, resolution, minimum aberration, fold-over
screening      Plackett-Burman, definitive screening designs, alias matrices
rsm            central composite and Box-Behnken designs, second-order models, canonical and ridge analysis
optimal        D-, A-, I-, G-criteria, coordinate exchange, efficiencies, augmentation
mixture        simplex designs, Scheffé models, extreme vertices, pseudo-components, Cox traces
blocking       randomised blocks, Latin and Graeco-Latin squares, BIBD, split-plot ANOVA
anova          fixed, random and mixed models, expected mean squares, nested designs, multiple comparisons
power          power and sample size for effects and the ANOVA F test, OC curves
robustdesign   crossed arrays, SN ratios, response models, transmitted variance
sequential     steepest ascent, EVOP, a budgeted screen-climb-model strategy
spacefilling   Latin hypercubes, Sobol, Halton, discrepancy
analysis       heredity-respecting selection, diagnostics, miscoded runs
linmod         the least-squares fitter used throughout
models         reference experiments (BHH, Montgomery) and simulators
datasets       the course data files
"""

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

__version__ = "0.1.0"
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
    "power",
    "robustdesign",
    "rsm",
    "screening",
    "sequential",
    "spacefilling",
    "special",
]
