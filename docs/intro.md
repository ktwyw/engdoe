# Design of Experiments from Scratch in Python

**Learning by Computing — 20 Executed Chapters, 20 Worked-Solution Notebooks, and a Pure-NumPy Experimental Design Library**

```{image} images/hero.gif
:alt: Sequential 2^2 screening with center points, Box-Wilson steepest ascent, and rotatable Central Composite Design locating the global yield optimum in 23 runs
:width: 650px
:align: center
```

An experiment is a deliberate perturbation applied to a physical or computational system, and the **experimental design** is the matrix chosen *before* any measurement is taken. Whether that matrix can separate main effects from interactions, protect conclusions against unmeasured furnace drift, respect hard-to-change split-plot factors, or reach a high-yield operating window inside a 40-run budget is determined entirely by the geometry and linear algebra of its columns.

This open computational textbook develops **Design of Experiments (DoE)** and **Response Surface Methodology (RSM)** from first principles in transparent, dependency-minimal NumPy (`engdoe`) and tests every theorem immediately in executable code:

1. **Randomization, Factorials & Unreplicated Screening (Part I, Chapters 00–03)**: Why randomization removes bias from nuisance drift, why replication supplies pure error, and why one-factor-at-a-time (OFAT) misses interactions while sacrificing $k$-fold contrast precision; $2^k$ orthogonal factorials and Yates' butterfly algorithm; Daniel half-normal plots, Lenth's pseudo standard error, Box–Meyer Bayesian active-effect posteriors, and heredity-respecting Mallows $C_p$ selection; and blocking via confounding, Latin/Graeco-Latin squares, and Balanced Incomplete Block Designs (BIBD).
2. **Fractional Factorials, Non-Regular Screening & Steepest Ascent (Part II, Chapters 04–06)**: Regular $2^{k-p}$ fractions over $\mathbb{Z}_2^k$, defining contrast subgroups, resolution, Fries–Hunter minimum aberration, clear effects, and fold-over de-aliasing; Plackett–Burman Hadamard screening, Jones–Nachtsheim Definitive Screening Designs (DSDs), and Morris elementary effects; and single-df center-point curvature tests paired with Box–Wilson steepest ascent.
3. **Response Surface Methodology & Optimal Exchange (Part III, Chapters 07–11)**: Rotatable, orthogonal, and face-centered Central Composite Designs (CCDs) with lack-of-fit vs. pure-error ANOVA and leave-one-out PRESS; Box–Behnken incomplete-block designs and Variance Dispersion Graphs; canonical eigen-decomposition and exact spectral Hoerl–Draper ridge analysis; $D$-, $A$-, $I$-, and $G$-optimal coordinate exchange with the Kiefer–Wolfowitz General Equivalence Theorem; and sequential stage-wise design augmentation and repair.
4. **Variance Components, Post-Hoc Inference & Split-Plots (Part IV, Chapters 12–14)**: Fixed, random, and restricted mixed-effects ANOVA, Cornfield–Tukey Expected Mean Squares (EMS), method-of-moments/REML variance components, and Satterthwaite synthesized degrees of freedom; Tukey studentized-range HSD, Dunnett control comparisons, Holm step-down, Scheffé simultaneous bounds, and orthogonal contrasts; and two-stratum split-plot experiments avoiding whole-plot pseudoreplication.
5. **Mixtures, Robust Design, Power, Computer Experiments & Capstone (Part V, Chapters 15–19)**: Scheffé canonical simplex polynomials, McLean–Anderson extreme vertices, Piepel boundary face centroids, $L$-pseudocomponents, and Cox traces; Taguchi orthogonal arrays and SN ratios contrasted against Welch–Shoemaker–Tsui–Wu combined-array transmitted-variance models; noncentral-$t$ and noncentral-$F$ power and operating-characteristic curves; Latin Hypercubes, Halton and Sobol' low-discrepancy nets, and Warnock's $L_2^{\ast}$ discrepancy; and a 40-run sequential catalytic-reactor optimization capstone.

## Pedagogical Design

Every chapter follows a consistent six-part self-study blueprint:

- **1. Learning Objectives and Engineering Context**: Concrete physical process, measurement units, and run budget.
- **2. Physical Principles and Mathematical Formulation**: Numbered display equations, coded-to-natural coordinate tables, and a hand-checkable small worked arithmetic example.
- **3. Inside the Algorithm**: Minimal pure-NumPy implementation built and checked with `assert` statements *before* calling `engdoe`, paired with explicit numerical watch-outs.
- **4. Library Workflow and Publication Visuals**: Clean `engdoe` workflows with 200-dpi Josey et al. (2024) publication figures and a *How to Read Figures 1 and 2* guide.
- **5. Engineering Interpretation, Failure Modes, Summary & Self-Check**: Diagnostic failure regimes and three collapsible `<details>` self-check Q&A cards.
- **6. Exercises & Worked Solutions**: Three tiered exercises (`[Verify]`, `[Diagnose]`, `[Extend]`) per chapter (`60` total), each paired with a complete executed notebook under **Worked Solutions**.

## Verification & Reproducibility

The core `engdoe` library depends on **NumPy only** (`dependencies = ["numpy>=1.24"]`). In the [Validation Report](VALIDATION.md), **206 automated checks** verify the package against published textbook analyses (Box, Hunter & Hunter 2005; Montgomery 2017; Cornell 2002; Wu & Hamada 2021), `scipy.stats`, `statsmodels`, and exact algebraic identities.

## Companion Open Textbooks

- [**Bayesian Optimization from Scratch in Python (`engbayesopt`)**](https://ktwyw.github.io/engbayesopt/) — Sequential Gaussian-process surrogates, acquisition policies, constrained/Pareto/multi-fidelity BO, and direct comparison with RSM (Chapter 16).
- [**Stochastic Processes & Uncertainty Quantification (`engstoch`)**](https://ktwyw.github.io/engstoch/) — Markov chains, Poisson processes, SDEs, and Monte Carlo variance reduction.
- [**Experimental Error Analysis & Uncertainty Propagation (`error-analysis`)**](https://ktwyw.github.io/error-analysis/) — GUM uncertainty budgets, weighted nonlinear least squares, bootstrap, and Bayesian calibration.
- [**Rheology for Engineers (`engrheo`)**](https://ktwyw.github.io/engrheo/) and the [**Computational Rheology Trilogy (`fundamentals`, `applied`, `advanced`)**](https://ktwyw.github.io/computational-rheology-fundamentals/) — Industrial viscometry, viscoelasticity, and non-Newtonian CFD.
