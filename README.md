<div align="center">

# Design of Experiments from Scratch in Python

**Learning by Computing — A Pure-NumPy Experimental Design Library, 20 Executed Chapters, and 20 Worked-Solution Notebooks**

[![book](https://github.com/ktwyw/engdoe/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engdoe/)
[![tests](https://github.com/ktwyw/engdoe/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engdoe/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-206%2F206%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-20%20chapters%20%2B%2020%20solutions-007ec6)](https://ktwyw.github.io/engdoe/)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<a href="https://ktwyw.github.io/engdoe/">
  <img src="docs/images/hero.gif" width="650" alt="Sequential 2^2 screening with center runs, Box-Wilson steepest ascent, and rotatable Central Composite Design locating the global yield peak in 23 runs">
</a>

**Read the interactive book:** [**https://ktwyw.github.io/engdoe/**](https://ktwyw.github.io/engdoe/)

</div>

`engdoe` implements **Design of Experiments (DoE)** and **Response Surface Methodology (RSM)** from first principles in dependency-free NumPy (`dependencies = ["numpy>=1.24"]`) and teaches every derivation by building and testing it in executable code:

- **Factorials, regular fractions & screening**: $2^k$ orthogonal factorials, Yates' butterfly algorithm, Daniel half-normal plots, Lenth's trimmed PSE, Box–Meyer Bayesian active-effect posteriors, heredity-respecting Mallows $C_p$ selection, $2^{k-p}$ defining subgroups with Fries–Hunter minimum aberration and fold-over, Plackett–Burman Hadamard matrices, Paley conference-matrix Definitive Screening Designs ($3 \le k \le 24$), and Morris randomized OAT elementary effects.
- **Response surfaces, optimal exchange & mixtures**: Center-point curvature tests, Box–Wilson steepest ascent, rotatable/orthogonal/face-centered Central Composite Designs, Box–Behnken incomplete-block designs ($3 \le k \le 7$), canonical analysis, exact spectral Hoerl–Draper ridge analysis, $D$-/$A$-/$I$-/$G$-optimal coordinate exchange with Kiefer–Wolfowitz $G$-efficiency, Scheffé canonical simplex polynomials, McLean–Anderson extreme vertices, Piepel boundary face centroids, and Cox effect traces.
- **Blocking, mixed-effects EMS, split-plots & multiple comparisons**: Randomized blocks, Latin and Graeco-Latin squares, Balanced Incomplete Block Designs with intra-block adjusted treatment ANOVA, two-stratum split-plot ANOVA, Cornfield–Tukey Expected Mean Squares, method-of-moments/REML variance components, Satterthwaite degrees of freedom, and Tukey HSD, Dunnett, Holm, Scheffé, and orthogonal contrasts.
- **Robust design, statistical power & computer experiments**: Taguchi orthogonal arrays (`L4`–`L27`) and SN ratios contrasted against Welch–Shoemaker–Tsui–Wu combined-array transmitted-variance models, noncentral-$t$ and noncentral-$F$ power/OC curves, maximin Latin Hypercubes, Halton and Sobol' low-discrepancy sequences, and Warnock's exact $L_2^{\ast}$ discrepancy.

## Quick Start

```python
from engdoe import factorial as fa, fractional as fr, models, rsm

mf = models.montgomery_filtration()
e = fa.effects(mf["X"], mf["y"])
L = fa.lenth(e["effects"][1:], e["names"][1:])
# L["pse"] == 2.625, round(L["me"], 2) == 6.75; active effects: ['A', 'C', 'D', 'AC', 'AD']

d = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
# 7 factors in 8 runs (Resolution III); 2FI aliases of A: d["aliases"]["A"][:3] == ['+BD', '+CE', '+FG']

mc = models.montgomery_chemical_ccd()
ca = rsm.canonical_analysis(rsm.second_order_fit(mc["X"], mc["y"]))
# Stationary maximum at (0.389, 0.306) in coded units, predicted yield 80.21%
```

## Verification and Statistical Calibration at a Glance

<div align="center">
<a href="docs/VALIDATION.md">
  <img src="docs/images/checks_overview.png" width="690" alt="Machine-precision algebraic and solver verification residuals alongside empirical two-stratum split-plot Type-I error calibration">
</a>
</div>

Every push runs **206 automated checks** in [`docs/VALIDATION.md`](docs/VALIDATION.md):

| Verification Tier | Scope | Checks | Tolerance / Criterion |
|---|---|---:|---|
| **Exact Identities** | Hadamard orthogonality $\mathbf{M}^\top\mathbf{M} = N\mathbf{I}$; Yates' butterfly vs. $\mathbf{M}^\top\mathbf{y}$; DSD fold-over orthogonality $\mathbf{D}^\top\mathbf{X}_{\text{2FI}} = \mathbf{0}$; orthogonal CCD pure quadratics; spectral ridge sphere constraint $\lVert\mathbf{x}(R)\rVert = R$; Kiefer–Wolfowitz $G\text{-eff} = 1$; Piepel polytope faces; Allen PRESS vs. $N$ LOO refits | `96/96` | $10^{-10}$ to $10^{-16}$ |
| **Textbook & Solver Benchmarks** | Box, Hunter & Hunter (2005) and Montgomery (2017) published analyses; `scipy.stats` extreme quantiles for noncentral $t$, noncentral $F$ ($\lambda = 500$), and studentized range; `scipy.stats.qmc` Sobol', Halton, and Warnock $L_2^{\ast}$; `statsmodels` OLS, Type-I/II ANOVA, Cook's $D_i$, and REML `MixedLM` | `78/78` | $10^{-4}$ to $10^{-12}$ |
| **Algorithmic & Data Diagnostics** | Minimum-aberration generator search ($2_{\text{IV}}^{9-4}$ in 32 runs); Morris screening on `simulator_5d`; Box–Meyer Bayesian posteriors; split-plot vs. pseudoreplicated CRD significance; D-optimal budgeted RSM recovery; `[SYNTHETIC TEACHING DATASET]` fault checks | `32/32` | Exact / quantitative bounds |

## Gallery

Click any figure to open the corresponding chapter notebook:

| | |
|:-:|:-:|
| [<img src="docs/images/half_normal.png" width="430" alt="Daniel half-normal plot, Lenth margins, and Box-Meyer posteriors">](notebooks/02_unreplicated_designs_and_lenth.ipynb)<br>**Ch 02 · Unreplicated Factorials**: Half-normal plot with Lenth's ME/SME and Box–Meyer Bayesian posteriors | [<img src="docs/images/surface.png" width="430" alt="Fitted CCD yield surface and Hoerl-Draper ridge locus">](notebooks/09_canonical_and_ridge_analysis.ipynb)<br>**Ch 07–09 · Response Surfaces & Ridge Analysis**: Chemical-process CCD contours, stationary peak, and Hoerl–Draper ridge locus |
| [<img src="docs/images/designs.png" width="430" alt="Scaled prediction variance and variance dispersion graph">](notebooks/08_box_behnken_and_design_comparison.ipynb)<br>**Ch 08–10 · Design Comparison**: Scaled prediction variance maps and Variance Dispersion Graph across CCDs and $3^2$ | [<img src="docs/images/ternary.png" width="430" alt="Scheffe quadratic mixture surface and Cox effect traces">](notebooks/15_mixture_experiments.ipynb)<br>**Ch 15 · Mixture Experiments**: Scheffé hardness surface, constrained Piepel sub-polytope, and Cox component traces |
| [<img src="docs/images/spacefilling.png" width="430" alt="Random, maximin LHS, and Sobol space-filling designs">](notebooks/18_space_filling_designs_for_computer_experiments.ipynb)<br>**Ch 18 · Computer Experiments**: Uniform random vs. maximin LHS vs. dyadic Sobol' nets and Warnock $L_2^{\ast}$ scaling | [<img src="docs/images/reactor_capstone.png" width="430" alt="40-run 5-D sequential reactor campaign">](notebooks/19_project_optimising_a_process_on_a_budget.ipynb)<br>**Ch 19 · 40-Run Reactor Capstone**: Sequential $2^{5-2}$ screen + steepest ascent + 3-D CCD vs. single-shot 5-D RSM |

## Course Curriculum (20 Chapters + 20 Worked Solutions)

Every chapter follows a six-part *Learning by Computing* blueprint (*Learning Objectives*, *Physical Principles and Mathematical Formulation*, *Inside the Algorithm*, *Library Workflow and Publication Visuals*, *Summary and `<details>` Self-Check Questions*, and `[Verify]` / `[Diagnose]` / `[Extend]` *Exercises*) and runs standalone locally or in Google Colab via [`notebooks/README.md`](notebooks/README.md) and [`solutions/README.md`](solutions/README.md).

| Ch | Chapter Notebook | Worked Solutions | Core Concepts & Engineering Case Study |
|:-:|---|:-:|---|
| **Part&nbsp;I** | **Randomization, Factorials & Unreplicated Screening** | | |
| 00 | [Why Design? Randomisation, Replication & OFAT](notebooks/00_why_design_randomisation_and_replication.ipynb) | [Solutions&nbsp;00](solutions/00_solutions.ipynb) | Nuisance time-drift bias, pure-error df, $k$-fold contrast precision, and OFAT interaction blindness |
| 01 | [Two-Level Factorial Designs](notebooks/01_two_level_factorials.ipynb) | [Solutions&nbsp;01](solutions/01_solutions.ipynb) | $2^k$ Hadamard orthogonality, Yates' butterfly algorithm, BHH pilot plant, and `reactor_2k4.csv` |
| 02 | [Unreplicated Designs and Lenth's Method](notebooks/02_unreplicated_designs_and_lenth.ipynb) | [Solutions&nbsp;02](solutions/02_solutions.ipynb) | Daniel half-normal plots, Lenth PSE/ME/SME, Box–Meyer posteriors, and heredity $C_p$ on $2^4$ filtration |
| 03 | [Blocking and Confounding](notebooks/03_blocking_and_confounding.ipynb) | [Solutions&nbsp;03](solutions/03_solutions.ipynb) | $2^q$ block confounding, generalized interactions, RCBD, Latin/Graeco-Latin squares, and intra-block BIBD |
| **Part&nbsp;II** | **Fractional Factorials, Non-Regular Screening & Ascent** | | |
| 04 | [Regular Fractions and Aliasing](notebooks/04_regular_fractions_and_aliasing.ipynb) | [Solutions&nbsp;04](solutions/04_solutions.ipynb) | $\mathbb{Z}_2^k$ defining subgroups, resolution, Fries–Hunter minimum aberration, clear effects, and fold-over |
| 05 | [Screening Designs](notebooks/05_screening_designs.ipynb) | [Solutions&nbsp;05](solutions/05_solutions.ipynb) | Alias matrix $\mathbf{A}$, Plackett–Burman $\pm 1/3$ partial aliasing, Paley DSDs, and Morris elementary effects |
| 06 | [Centre Points and Steepest Ascent](notebooks/06_centre_points_and_steepest_ascent.ipynb) | [Solutions&nbsp;06](solutions/06_solutions.ipynb) | Single-df pure-quadratic curvature test, Box–Wilson steepest ascent, and coded-scale sensitivity |
| **Part&nbsp;III** | **Response Surface Methodology & Optimal Exchange** | | |
| 07 | [Central Composite Designs & Second-Order Model](notebooks/07_central_composite_designs_and_the_second_order_model.ipynb) | [Solutions&nbsp;07](solutions/07_solutions.ipynb) | Fourth-moment rotatability $\alpha = n_F^{1/4}$, orthogonal CCDs, lack-of-fit vs. pure error, and Allen PRESS |
| 08 | [Box–Behnken Designs and Design Comparison](notebooks/08_box_behnken_and_design_comparison.ipynb) | [Solutions&nbsp;08](solutions/08_solutions.ipynb) | Incomplete-block 3-level Box–Behnken ($k = 3\dots 7$), Scaled Prediction Variance, and Variance Dispersion Graphs |
| 09 | [Canonical and Ridge Analysis](notebooks/09_canonical_and_ridge_analysis.ipynb) | [Solutions&nbsp;09](solutions/09_solutions.ipynb) | Stationary points, canonical eigenmodes, spectral Hoerl–Draper ridge analysis, and bootstrap confidence clouds |
| 10 | [Optimal Designs by Coordinate Exchange](notebooks/10_optimal_designs_by_exchange.ipynb) | [Solutions&nbsp;10](solutions/10_solutions.ipynb) | $D$-, $A$-, $I$-, and $G$-optimality, Kiefer–Wolfowitz equivalence, and constrained reactor regions |
| 11 | [Augmenting Designs & Sequential Assembly](notebooks/11_augmenting_designs_and_sequential_assembly.ipynb) | [Solutions&nbsp;11](solutions/11_solutions.ipynb) | Orthogonal block augmentation into CCDs, $D$-optimal run repair, and diagnosing miscoded runs |
| **Part&nbsp;IV** | **Variance Components, Post-Hoc Inference & Split-Plots** | | |
| 12 | [Random and Mixed-Effects ANOVA](notebooks/12_random_and_mixed_effects_anova.ipynb) | [Solutions&nbsp;12](solutions/12_solutions.ipynb) | Cornfield–Tukey EMS rules, method-of-moments vs. REML variance components, nested hierarchies, and Satterthwaite df |
| 13 | [Multiple Comparisons and Contrasts](notebooks/13_multiple_comparisons_and_contrasts.ipynb) | [Solutions&nbsp;13](solutions/13_solutions.ipynb) | Studentized-range Tukey HSD, Dunnett control comparisons, Holm, Scheffé, and planned wafer-etch contrasts |
| 14 | [Split-Plot Designs](notebooks/14_split_plot_designs.ipynb) | [Solutions&nbsp;14](solutions/14_solutions.ipynb) | Hard-to-change factors, whole-plot vs. subplot error strata on `oven_splitplot.csv`, and pseudoreplication traps |
| **Part&nbsp;V** | **Mixtures, Robust Design, Power, Computer Experiments & Capstone** | | |
| 15 | [Mixture Experiments](notebooks/15_mixture_experiments.ipynb) | [Solutions&nbsp;15](solutions/15_solutions.ipynb) | Scheffé canonical polynomials, McLean–Anderson extreme vertices, Piepel face centroids, and `coating_mixture.csv` |
| 16 | [Robust Parameter Design](notebooks/16_robust_parameter_design.ipynb) | [Solutions&nbsp;16](solutions/16_solutions.ipynb) | Taguchi orthogonal arrays (`L4`–`L27`) & SN ratios vs. combined-array transmitted noise variance |
| 17 | [Power and Sample Size](notebooks/17_power_and_sample_size.ipynb) | [Solutions&nbsp;17](solutions/17_solutions.ipynb) | Noncentral-$t$ and noncentral-$F$ power, Pearson–Hartley OC curves, detectable effects, and post-hoc power fallacy |
| 18 | [Space-Filling Designs for Computer Experiments](notebooks/18_space_filling_designs_for_computer_experiments.ipynb) | [Solutions&nbsp;18](solutions/18_solutions.ipynb) | Maximin LHS, Halton and Joe–Kuo Sobol' sequences, Warnock $L_2^{\ast}$ discrepancy, and `simulator_lhs.csv` |
| 19 | [Capstone: Process Optimization on a 40-Run Budget](notebooks/19_project_optimising_a_process_on_a_budget.ipynb) | [Solutions&nbsp;19](solutions/19_solutions.ipynb) | 5-factor sequential screen ($2^{5-2}$) $\to$ steepest ascent $\to$ 3-D rotatable CCD $\to$ confirmation runs |

Mathematical derivations, notation tables, and primary references are collected in [`docs/THEORY.md`](docs/THEORY.md), [`docs/notation.md`](docs/notation.md), and [`docs/references.md`](docs/references.md).

## Package Architecture (`src/engdoe/`)

| Module | Responsibility |
|---|---|
| `factorial` | $2^k$ and general factorials, orthogonal contrasts, Yates' algorithm, replicated SEs, Lenth PSE/ME/SME, half-normal plots, curvature test, block confounding |
| `fractional` | Regular $2^{k-p}$ designs, $\mathbb{Z}_2^k$ defining subgroups, alias tables, clear effects, fold-over, projection, minimum-aberration generator search |
| `screening` | Plackett–Burman Hadamard matrices (`12, 20, 24` runs), Paley conference matrices & Definitive Screening Designs (`3..24` factors), Morris elementary effects, alias matrices |
| `rsm` | Rotatable/orthogonal/face-centered CCDs, Box–Behnken (`3..7` factors), second-order fits, canonical analysis, exact spectral Hoerl–Draper ridge analysis, Variance Dispersion Graphs |
| `optimal` | $D$-, $A$-, exact moment-matrix $I$-, and vertex-augmented $G$-criteria, Meyer–Nachtsheim coordinate exchange, Kiefer–Wolfowitz $G$-efficiency, design augmentation |
| `mixture` | Simplex-lattice, simplex-centroid, and simplex-axial designs, Scheffé linear/quadratic/special-cubic/full-cubic models, extreme vertices, Piepel face centroids, $L$-pseudocomponents, Cox traces |
| `blocking` | Randomized complete blocks, Latin & Graeco-Latin squares, unreduced/reduced BIBDs with intra-block adjusted treatment ANOVA, two-stratum split-plot layouts & ANOVA |
| `anova` | One-way, balanced two-way (fixed/random/mixed), and two-stage nested ANOVA, Cornfield–Tukey EMS, variance components, Satterthwaite df, Tukey HSD, Dunnett, Holm, Scheffé, contrasts |
| `power` | Noncentral-$t$ factorial effect power & detectable effect, noncentral-$F$ one-way ANOVA power & sample size, operating-characteristic curves |
| `robustdesign` | Taguchi orthogonal arrays (`L4, L8, L9, L12, L16, L18, L27`), crossed arrays, SN ratios, combined control $\times$ noise response models, transmitted variance, delta-method error propagation |
| `sequential` | Steepest-ascent paths & stopping rule, Evolutionary Operation (EVOP) cycles, budget-capped screen-climb-RSM workflow with D-optimal fallback |
| `spacefilling` | Random and maximin Latin Hypercubes, arbitrary-dimension Halton sequences, Joe–Kuo Sobol' sequences, Warnock's $L_2^{\ast}$ discrepancy |
| `analysis`, `linmod` | SVD rank-checked OLS, lack-of-fit vs. pure-error ANOVA, Allen PRESS & $R_{\text{pred}}^2$, AIC/AICc/BIC, heredity-respecting selection, Box–Meyer posteriors, Cook's $D_i$, raw Durbin–Watson |
| `models`, `datasets` | Published BHH and Montgomery verification tables, synthetic engineering simulators, and 7 bundled `[SYNTHETIC TEACHING DATASET]` CSV logs |
| `special` | Pure-NumPy AS 241 `norm_ppf`, incomplete gamma/beta, dynamically bracketed $\chi^2$, Student's $t$, $F$, studentized-range, and mode-centered noncentral-$t$/$F$ distributions |
| `plotting` | Lazy-loaded Matplotlib publication styling (`josey2024` 14-stop *Nature* palette, 4-spine boxed axes, 4-side inward ticks) |

## Installation

```bash
# Core pure-NumPy package only
pip install "engdoe @ git+https://github.com/ktwyw/engdoe.git"

# With Matplotlib, SciPy, pandas, and JupyterLab for running the 40 notebooks
pip install "engdoe[notebooks] @ git+https://github.com/ktwyw/engdoe.git"

# Editable development install + full verification suite
git clone https://github.com/ktwyw/engdoe.git
cd engdoe
pip install -e ".[dev,book]"
pytest -q
python docs/validate.py --strict
python tools/build_notebooks.py --check
```

## Companion Open Textbooks

- [`engbayesopt`](https://github.com/ktwyw/engbayesopt) — Bayesian Optimization from Scratch in Python (sequential Gaussian-process surrogates, acquisition policies, and direct comparison with RSM in Chapter 16).
- [`engregress`](https://github.com/ktwyw/engregress) and [`error-analysis`](https://github.com/ktwyw/error-analysis) — Regression Analysis, GUM Uncertainty Propagation, Nonlinear Least Squares, and Experimental Calibration.
- [`engstoch`](https://github.com/ktwyw/engstoch) — Stochastic Processes and Monte Carlo Simulation in Python.
- [`engrheo`](https://github.com/ktwyw/engrheo), [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied), and [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced) — Industrial and Computational Rheology Series.
- [`polyphys`](https://github.com/ktwyw/polyphys), [`molecular-simulations-1-foundations`](https://github.com/ktwyw/molecular-simulations-1-foundations), and [`computational-materials-science`](https://github.com/ktwyw/computational-materials-science) — Polymer Physics, Molecular Simulations, and Materials Modeling.

## Author

Yanwei Wang · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or its code in teaching or research, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026engdoe,
  author  = {Wang, Yanwei},
  title   = {Design of Experiments from Scratch in Python --- Learning by Computing},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/ktwyw/engdoe}
}
```

## License

- **Code** (`src/engdoe/`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`): MIT ([`LICENSE`](LICENSE))
- **Original text, figures, notebook outputs, and synthetic course datasets** (`docs/`, `notebooks/`, `solutions/`, `src/engdoe/data/`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)); third-party published textbook benchmark tables quoted in `src/engdoe/models.py` remain under the conditions of their original sources (see [`DATA_LICENSE.md`](DATA_LICENSE.md))
