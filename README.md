<div align="center">

# engdoe

**Design of experiments from scratch: a validated NumPy library, course data with documented faults, and a 20-notebook course with worked solutions.**

[![tests](https://github.com/ktwyw/engdoe/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engdoe/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-167%2F167%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-20%20%2B%2020%20solutions-orange)](notebooks)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<img src="docs/images/hero.gif" width="560" alt="A factorial screen, a path of steepest ascent and a central composite design, run in sequence over a response surface">

</div>

`engdoe` implements the design and analysis of experiments in plain NumPy and teaches it through
computation. Two-level factorials with effects by contrasts, Yates' algorithm and Lenth's method;
fractional factorials with their defining relations, alias structures, resolution, minimum aberration and
fold-overs; Plackett-Burman and definitive screening designs; central composite and Box-Behnken designs
with canonical and ridge analysis; D-, A-, I- and G-optimal designs by coordinate exchange; mixture designs
and Scheffé models; blocking, Latin squares, incomplete blocks and split plots; ANOVA with fixed, random and
mixed effects, expected mean squares, variance components and multiple comparisons; power and sample size;
robust parameter design; sequential strategies; and space-filling designs for computer experiments. The core
depends on NumPy only; the published analyses of Box, Hunter & Hunter and Montgomery, SciPy and statsmodels
are used to check it.

```python
import numpy as np
from engdoe import factorial, fractional, rsm, models

mf = models.montgomery_filtration()                       # the classic unreplicated 2^4
e = factorial.effects(mf["X"], mf["y"])                   # effects by contrasts: A 21.6, AC -18.1, AD 16.6, ...
L = factorial.lenth(e["effects"][1:], e["names"][1:])     # PSE = 2.625, ME = 6.74: A, C, D, AC, AD active
d = fractional.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])   # 7 factors in 8 runs; d["aliases"]["A"] = ['+BD', '+CE', '+FG']
ccd = rsm.central_composite(3, "rotatable", n_center=6)   # 20 runs, alpha = 1.682
```

## Why engdoe?

- **Every method validated.** 167 checks in [`docs/VALIDATION.md`](docs/VALIDATION.md), rerun in CI: the seven
  effects of Box, Hunter & Hunter's pilot plant, Montgomery's filtration effects with Lenth's PSE = 2.625 and
  ME = 6.74, his chemical-process CCD coefficients and stationary point, the plasma-etch F = 66.80 and Tukey
  T = 33.09; statsmodels ANOVA and split-plot sums of squares; SciPy's noncentral distributions, studentized
  range, Sobol and Halton sequences; and the theory - orthogonality, aliasing, rotatability, D-optimality of
  the 2ᵏ and 3², DSD orthogonality, the expected mean squares of random and mixed models.
- **Designs as matrices with properties you can compute.** Alias matrices, word-length patterns,
  prediction-variance maps, variance dispersion graphs, D-efficiencies, projections - the questions "what can
  this design estimate, how precisely, and what does it confound?" are answered before any data exist.
- **Data with faults, decisions recorded.** A reactor 2⁴ with one run executed at the wrong level (found by its
  residual); a screening fraction with an aliased interaction; a saddle-shaped viscosity surface; a split-plot
  oven experiment where the wrong analysis is the default; a bounded mixture with a blend that sums to 0.98.
- **Failures taught, not avoided.** Sequential experiments that find a drift instead of an effect; OFAT that
  cannot see an interaction; Lenth's method losing its power when sparsity fails; a real interaction appearing
  as a main effect in a saturated screen; a four-block scheme that confounds more than intended; a random factor
  treated as fixed; a split plot tested against the wrong error; a Box-Behnken design that is not rotatable
  for k = 3; a climb that walks out of the factor ranges.

## What's inside

| Module | Contents |
|---|---|
| `factorial` | 2ᵏ and general factorials, model matrices, effects, Yates' algorithm, replicated effects, Lenth's PSE/ME/SME, half-normal and normal plots, centre-point curvature test, blocking by confounding |
| `fractional` | 2ᵏ⁻ᵖ from generators, defining relation, word-length pattern, resolution, alias structure, fold-over (full or on a factor), projection, generator search ranked by minimum aberration |
| `screening` | Plackett-Burman (4-24 runs), Sylvester Hadamard, conference matrices (Paley, orders 6-24), definitive screening designs, alias matrices, column correlations |
| `rsm` | central composite (rotatable, face-centred, orthogonal), Box-Behnken, second-order fits with lack-of-fit and pure-error ANOVA, canonical analysis, ridge analysis, steepest ascent, prediction variance, variance dispersion graphs, rotatability |
| `optimal` | D-, A-, I-, G-criteria, coordinate exchange on grids with fixed rows, D- and A-efficiencies, augmentation, leverage profiles |
| `mixture` | simplex lattice, centroid and augmented designs, Scheffé linear/quadratic/special-cubic models, extreme vertices, face centroids, pseudo-components, Cox traces, ternary coordinates |
| `blocking` | randomised complete blocks, Latin and Graeco-Latin squares, balanced incomplete blocks, split-plot layouts and split-plot ANOVA with both error strata |
| `anova` | one-way (fixed/random), two-way (fixed/random/mixed) with expected mean squares and variance components, nested designs, Tukey HSD, Fisher LSD, Bonferroni, Dunnett (Monte Carlo), contrasts |
| `power` | effect power (noncentral t), ANOVA power (noncentral F), replicates and sample size, OC curves, detectable effect |
| `robustdesign` | crossed arrays, Taguchi SN ratios, inner/outer analysis, the response model with control × noise interactions, transmitted variance, propagation of error, L8 |
| `sequential` | steepest-ascent paths and climbs, EVOP cycles, a budgeted screen → climb → model strategy |
| `spacefilling` | Latin hypercubes, maximin exchange, Sobol (to 8 dimensions), Halton, L2-star discrepancy, minimum distance, column correlation |
| `analysis` | heredity-respecting selection (Cp with σ from Lenth), residual diagnostics, miscoded-run analysis, effect sparsity summaries |
| `special` | normal, t, F, chi-square, noncentral t and F, studentized range |
| `models` | BHH pilot plant, Montgomery filtration, chemical CCD and plasma etch with published values; reactor, hill, viscosity and 5-input simulators |
| `datasets` | reactor_2k4, screening_2k7_3, viscosity_ccd, oven_splitplot, coating_mixture, robust_taguchi, simulator_lhs |

## Learn: the course

Twenty executed notebooks, each with learning objectives, an "Inside the algorithm" cell that rebuilds a
method by hand and checks it against the library, and exercises with an "Implement it yourself" task; every
exercise has a worked solution in [`solutions/`](solutions). They open in Google Colab.

| # | Notebook | What it establishes |
|---|---|---|
| 00 | [Why design?](notebooks/00_why_design_randomisation_and_replication.ipynb) | randomisation vs drift, replication and pure error, OFAT and interactions, a design as a matrix |
| 01 | [Two-level factorials](notebooks/01_two_level_factorials.ipynb) | standard order, contrasts, Yates, regression, interaction plots, the reactor's miscoded run |
| 02 | [Unreplicated designs](notebooks/02_unreplicated_designs_and_lenth.ipynb) | half-normal plots, Lenth's PSE, its error rates by simulation, pooling |
| 03 | [Blocking and confounding](notebooks/03_blocking_and_confounding.ipynb) | confounding with blocks, generalised interactions, RCBD, Latin squares, BIBD |
| 04 | [Fractional factorials](notebooks/04_regular_fractions_and_aliasing.ipynb) | generators, defining relations, aliases, resolution, minimum aberration, fold-over |
| 05 | [Screening designs](notebooks/05_screening_designs.ipynb) | Plackett-Burman, DSDs, alias matrices, screening the coating line |
| 06 | [Centre points and steepest ascent](notebooks/06_centre_points_and_steepest_ascent.ipynb) | curvature test, the path, step sizes and stopping rules under noise |
| 07 | [Central composite designs](notebooks/07_central_composite_designs_and_the_second_order_model.ipynb) | rotatability, Montgomery's CCD, lack of fit, the fitted surface, a saddle |
| 08 | [Box-Behnken and design comparison](notebooks/08_box_behnken_and_design_comparison.ipynb) | prediction variance, variance dispersion graphs, centre runs, augmentation into a CCD |
| 09 | [Canonical and ridge analysis](notebooks/09_canonical_and_ridge_analysis.ipynb) | stationary points, eigenvalues, ridge loci, bootstrap uncertainty of the optimum |
| 10 | [Optimal designs](notebooks/10_optimal_designs_by_exchange.ipynb) | D/A/I/G criteria, coordinate exchange, classical designs recovered, irregular regions |
| 11 | [Augmenting designs](notebooks/11_augmenting_designs_and_sequential_assembly.ipynb) | de-aliasing with few runs, growing a factorial into a CCD, blocks between stages |
| 12 | [Random and mixed effects](notebooks/12_random_and_mixed_effects_anova.ipynb) | expected mean squares, variance components, the wrong denominator, nested designs |
| 13 | [Multiple comparisons](notebooks/13_multiple_comparisons_and_contrasts.ipynb) | Tukey, Dunnett, LSD, Bonferroni, family-wise error, planned contrasts |
| 14 | [Split-plot designs](notebooks/14_split_plot_designs.ipynb) | two error strata, the oven experiment, the wrong analysis, where to put the factor of interest |
| 15 | [Mixture experiments](notebooks/15_mixture_experiments.ipynb) | simplex designs, Scheffé models, bounds and pseudo-components, Cox traces, the coating data |
| 16 | [Robust parameter design](notebooks/16_robust_parameter_design.ipynb) | crossed arrays, SN ratios, the response model, transmitted variance, combined arrays |
| 17 | [Power and sample size](notebooks/17_power_and_sample_size.ipynb) | noncentral t and F, replicates, detectable effects, OC curves |
| 18 | [Space-filling designs](notebooks/18_space_filling_designs_for_computer_experiments.ipynb) | LHS, maximin, Sobol, Halton, discrepancy, projections, a surrogate for a simulator |
| 19 | [Project: a reactor on a budget](notebooks/19_project_optimising_a_process_on_a_budget.ipynb) | screen → climb → CCD in 40 runs, a recommendation with its uncertainty and limits |

The theory behind each method, with references, is in [`docs/THEORY.md`](docs/THEORY.md).

## Gallery

| | |
|:-:|:-:|
| <img src="docs/images/half_normal.png" width="440"><br>Montgomery's 2⁴: half-normal plot with Lenth's margin | <img src="docs/images/designs.png" width="440"><br>Prediction variance of three second-order designs |
| <img src="docs/images/surface.png" width="330"><br>CCD, fitted surface and its maximum | <img src="docs/images/ternary.png" width="330"><br>A mixture design and its Scheffé surface |
| <img src="docs/images/spacefilling.png" width="440"><br>Random, maximin LHS and Sobol points | |

## Install

```bash
pip install "engdoe @ git+https://github.com/ktwyw/engdoe"
pip install "engdoe[notebooks] @ git+https://github.com/ktwyw/engdoe"      # with SciPy, Matplotlib, pandas, JupyterLab
git clone https://github.com/ktwyw/engdoe && cd engdoe && pip install -e ".[dev]"   # development
```

## Validation at a glance

| Reference | What is checked | Agreement |
|---|---|---|
| Box, Hunter & Hunter | the 2³ pilot-plant effects | exact |
| Montgomery | filtration effects, Lenth's PSE and ME, the chemical CCD coefficients and stationary point, plasma-etch F and MS_E, Tukey's T, Fisher's LSD, Dunnett's d, the 2⁶⁻² and 2⁷⁻⁴ designs, BIBD parameters | printed precision |
| statsmodels | replicated-effect standard errors, two-way and split-plot sums of squares, one-way variance components vs REML | 10⁻⁸ or better |
| SciPy | noncentral t and F, studentized range, F quantiles, one-way F, Tukey intervals, Sobol and Halton points, L2-star discrepancy | 10⁻⁶ to 10⁻¹² |
| Theory | orthogonality of 2ᵏ, PB and DSD designs; defining relations, aliases and projections; rotatability; D-optimality of the 2ᵏ and 3²; the equivalence of effects, Yates and regression; expected mean squares; power formulas by simulation | as stated |
| Data | the course files reproduce their generating models and show the documented faults | as stated |

## Companion

The response-surface and sequential methods at the end of this course are where Bayesian optimisation
begins; a companion repository on that topic uses `engdoe`'s designs as its initial points.

## Author

**Yanwei Wang** - personal open-source project.
[GitHub @ktwyw](https://github.com/ktwyw) · [ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) ·
wangyanwei@gmail.com

Also by the author: [engregress](https://github.com/ktwyw/engregress), [engstoch](https://github.com/ktwyw/engstoch),
[englincontrol](https://github.com/ktwyw/englincontrol), [engnumeric](https://github.com/ktwyw/engnumeric), [engmolines](https://github.com/ktwyw/engmolines),
[engmath](https://github.com/ktwyw/engmath), [engstat](https://github.com/ktwyw/engstat), [fluidmech](https://github.com/ktwyw/fluidmech),
[engrheo](https://github.com/ktwyw/engrheo), [engthermo](https://github.com/ktwyw/engthermo), [engcolloid](https://github.com/ktwyw/engcolloid),
[engdiscrete](https://github.com/ktwyw/engdiscrete), [engreact](https://github.com/ktwyw/engreact), [engsep](https://github.com/ktwyw/engsep) and
[engbalance](https://github.com/ktwyw/engbalance).

## License

MIT - see [LICENSE](LICENSE). Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
