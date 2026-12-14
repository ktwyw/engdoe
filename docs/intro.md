# Design of Experiments from Scratch in Python

**Learning by Computing — A Self-Study Open Textbook of 20 Executed Chapters, 20 Worked-Solution Tutorials, and a Pure-NumPy Experimental Design Library**

```{image} images/hero.gif
:alt: Sequential 2^2 screening with center points, Box-Wilson steepest ascent, and rotatable Central Composite Design locating the global yield optimum in 23 runs
:width: 650px
:align: center
```

## Welcome: What Is Design of Experiments, and Why Not Change One Knob at a Time?

Suppose you are asked to improve the yield of a chemical reactor, the peel strength of a polymer coating, the etch uniformity of a semiconductor plasma chamber, or the accuracy of a finite-element simulator. You have several controllable knobs — temperature, residence time, catalyst type, pressure, blend composition — a noisy measurement gauge, and budget for only 12 to 40 runs before the plant schedule closes.

Most engineers are initially taught **one-factor-at-a-time (OFAT)** testing: hold every knob fixed at today's baseline, sweep temperature alone to pick a "best" temperature, freeze temperature there, then sweep catalyst or time next. Despite feeling intuitive, OFAT has three severe blind spots that this book teaches you to diagnose and overcome:

1. **OFAT misses synergy and antagonism (interactions).** Suppose switching from Catalyst A to Catalyst B raises yield by $+13\%$ at $160~^\circ\text{C}$, whereas at $180~^\circ\text{C}$ Catalyst B unlocks $+33\%$ yield. Varying one knob from a fixed corner explores only two perpendicular lines and completely misses the high-yield diagonal quadrant where high temperature and Catalyst B act together.
2. **OFAT wastes experimental precision.** In a balanced $2^3$ factorial of $N = 8$ runs across 3 knobs, *every single run* is used simultaneously to compare low vs. high temperature ($4$ runs vs. $4$ runs), low vs. high concentration ($4$ vs. $4$), and Catalyst A vs. B ($4$ vs. $4$). Matching that $4$-versus-$4$ contrast precision one knob at a time requires $16$ to $24$ runs instead of $8$.
3. **Unrandomized schedules confuse process drift with real physics.** If you test Catalyst A all morning while cooling water warms up and Catalyst B all afternoon, afternoon drift masquerades as a catalyst breakthrough.

**Design of Experiments (DoE)** is the discipline of choosing the matrix of experimental settings *before* any measurement is collected — paired with **randomization**, **replication**, and **blocking** — so that real physical effects stand out clearly above noise and drift within a strict run budget.

---

## Before You Start Chapter 00: Coded Coordinates ($x_j \in [-1, +1]$)

Physical variables carry incomparable units: reactor temperature might vary over $[160, 200]~^\circ\text{C}$ (a span of $40~^\circ\text{C}$), whereas catalyst loading varies over $[1.0, 3.0]\text{ wt\%}$ (a span of $2.0\text{ wt\%}$). Comparing a raw slope of $0.3~\%/^\circ\text{C}$ against $5.0~\%/\text{wt\%}$ tells you nothing about which knob matters more across your actual operating window, and squaring numbers like $200^2 = 40{,}000$ makes regression matrices numerically ill-conditioned.

Throughout DoE, we convert every natural variable $u_j \in [u_{j,\text{low}}, u_{j,\text{high}}]$ into a dimensionless **coded coordinate** $x_j$ centered at $0$ with corners at $-1$ and $+1$:

$$
u_{j,0} = \frac{u_{j,\text{high}} + u_{j,\text{low}}}{2}, \qquad \Delta u_j = \frac{u_{j,\text{high}} - u_{j,\text{low}}}{2}, \qquad x_j = \frac{u_j - u_{j,0}}{\Delta u_j}.
$$

| Physical Setting | Natural Temperature $u_1$ | Coded $x_1 = (u_1 - 180)/20$ | Natural Catalyst $u_2$ | Coded $x_2 = (u_2 - 2.0)/1.0$ |
|---|---:|---:|---:|---:|
| Low corner | $160~^\circ\text{C}$ | $-1$ | $1.0\text{ wt\%}$ | $-1$ |
| Center point | $180~^\circ\text{C}$ | $0$ | $2.0\text{ wt\%}$ | $0$ |
| High corner | $200~^\circ\text{C}$ | $+1$ | $3.0\text{ wt\%}$ | $+1$ |
| Rotatable CCD axial star ($k = 2$) | $208.3~^\circ\text{C}$ | $+\sqrt{2} \approx +1.414$ | $3.414\text{ wt\%}$ | $+1.414$ |

---

## Seven Core Concepts in Plain English

```{tip}
Keep this quick glossary in mind as you read; every mathematical formula in the book is simply a precise version of one of these seven experimental ideas.
```

| Term | Plain-English Meaning | Where You Master It |
|---|---|---|
| **Factor, Level & Run** | A **factor** is a knob you control (temperature, recipe, vendor); a **level** is a specific setting ($-1, 0, +1$); a **run** is one complete independent setup and measurement of the process. | [Ch 00](../notebooks/00_why_design_randomisation_and_replication.ipynb)–[Ch 01](../notebooks/01_two_level_factorials.ipynb) |
| **Full Effect ($\tau_j$) vs. Half-Effect ($\beta_j$)** | The **full factorial effect** $\hat{\tau}_j = \bar{y}_{+} - \bar{y}_{-}$ is the total response change from the low corner ($x_j = -1$) to the high corner ($x_j = +1$), a coded step of $\Delta x_j = 2$. In regression $y = \beta_0 + \beta_j x_j + \dots$, the slope $\hat{\beta}_j$ measures change per *unit* step ($\Delta x_j = 1$, center to corner), so **$\hat{\tau}_j = 2\hat{\beta}_j$ always**. | [Ch 00](../notebooks/00_why_design_randomisation_and_replication.ipynb), [Notation](notation.md) |
| **Interaction ($AB$)** | Two factors **interact** when the effect of Factor $A$ depends on the setting of Factor $B$. Mathematically, the $AB$ column is simply the row-by-row product $x_A \cdot x_B$. | [Ch 00](../notebooks/00_why_design_randomisation_and_replication.ipynb)–[Ch 01](../notebooks/01_two_level_factorials.ipynb) |
| **Effect Sparsity & Lenth's Method** | When you test 7 to 15 knobs in a single unreplicated campaign, usually only 2 to 4 effects dominate (**Pareto / sparsity principle**) while the remaining contrasts reflect background noise. **Half-normal plots** and **Lenth's median PSE** use the quiet contrasts as a built-in noise yardstick. | [Ch 02](../notebooks/02_unreplicated_designs_and_lenth.ipynb) |
| **Aliasing & Resolution** | To test 7 knobs in 16 runs instead of 128 ($2^{7-3}$), we deliberately reuse high-order interaction columns for added knobs. Two effects that share the same column sum together (**are aliased**). **Resolution IV** keeps every main effect completely free of two-factor interactions; **fold-over** runs untangle ambiguous pairs afterward. | [Ch 04](../notebooks/04_regular_fractions_and_aliasing.ipynb)–[Ch 05](../notebooks/05_screening_designs.ipynb), [Ch 11](../notebooks/11_augmenting_designs_and_sequential_assembly.ipynb) |
| **Pure Error vs. Lack of Fit** | **Pure error** measures repeatability across genuine replicate runs at identical settings (e.g. 5 center batches) — it never depends on whether your model equation is right. **Lack of fit** compares model errors at distinct sites against pure error: a **small** Regression $p$-value ($p < 0.05$) means real signal was found, whereas a **large** Lack-of-Fit $p$-value ($p > 0.05$) is *good news* meaning your polynomial fits within experimental repeatability. | [Ch 00](../notebooks/00_why_design_randomisation_and_replication.ipynb), [Ch 06](../notebooks/06_centre_points_and_steepest_ascent.ipynb)–[Ch 07](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb) |
| **Hard-to-Change Factors (Split-Plots)** | If heating a kiln takes 4 hours, baking 4 recipes simultaneously inside one kiln heat does *not* give 4 independent temperature replicates. Split-plot ANOVA separates whole-heat noise from tray-to-tray noise so you do not commit false-positive **pseudoreplication**. | [Ch 12](../notebooks/12_random_and_mixed_effects_anova.ipynb), [Ch 14](../notebooks/14_split_plot_designs.ipynb) |

---

## Which Chapter Solves My Engineering Problem?

```mermaid
flowchart TD
    Start["What kind of system & goal do you have?"] --> Det{"Physical noisy lab/plant<br/>or deterministic simulator?"}
    Det -->|"Deterministic FEM / CFD / ODE code<br/>(zero replicate noise)"| Comp["Computer Experiments:<br/>Morris screening (Ch 05)<br/>Maximin LHS, Halton & Sobol' QMC (Ch 18)"]
    Det -->|"Noisy physical experiment"| Mix{"Do ingredient proportions<br/>have to sum to 100%?"}
    Mix -->|"Yes (blends, alloys, coatings)"|Ch15["Mixture Experiments:<br/>Scheffe models, Piepel polytopes & Cox traces (Ch 15)"]
    Mix -->|"No (independent process setpoints)"| Stage{"Where are you in the<br/>experimental campaign?"}
    Stage -->|"Planning run count / comparing<br/>discrete groups or batches"| Plan["Sizing & Multi-Group ANOVA:<br/>Randomization & replication (Ch 00)<br/>Random lots, EMS & REML (Ch 12)<br/>Tukey, Dunnett, Holm & contrasts (Ch 13)<br/>Power & sample size (Ch 17)"]
    Stage -->|"Many candidate knobs (5 to 15)<br/>Need lean screening"| Screen["Factorials & Screening:<br/>2^k & Yates' algorithm (Ch 01)<br/>Unreplicated Lenth & Box-Meyer (Ch 02)<br/>2^(k-p) fractions & fold-over (Ch 04)<br/>Plackett-Burman & Definitive Screening (Ch 05)"]
    Stage -->|"Active knobs known;<br/>climbing & mapping curved peak"| RSM["Steepest Ascent & Response Surfaces:<br/>Center curvature & steepest ascent (Ch 06)<br/>Central Composite Designs (Ch 07)<br/>Box-Behnken & Variance Dispersion (Ch 08)<br/>Canonical & Hoerl-Draper ridge analysis (Ch 09)<br/>End-to-end 40-run capstone (Ch 19)"]
    Stage -->|"Constrained domain, hard-to-change<br/>oven, or field-noise robustness"| Constr["Practical Plant Constraints:<br/>Blocks, Latin squares & BIBDs (Ch 03)<br/>D/A/I/G-optimal coordinate exchange (Ch 10)<br/>Stage-wise augmentation & repair (Ch 11)<br/>Split-plot two-stratum designs (Ch 14)<br/>Taguchi vs combined-array robustness (Ch 16)"]
```

---

## Four Guided Self-Study Pathways

You do **not** need an advanced statistics background to work through this book — only basic calculus, introductory probability (means, variances, normal/Student-$t$ curves), and elementary matrix multiplication. Every advanced tool is built from scratch in 15 to 40 lines of readable NumPy before calling any library helper.

1. **Pathway A — Industrial Process Optimization Core (~12 hours)**:
   Start with [Ch 00 (Randomization & OFAT)](../notebooks/00_why_design_randomisation_and_replication.ipynb), [Ch 01 ($2^k$ Factorials)](../notebooks/01_two_level_factorials.ipynb), [Ch 02 (Unreplicated Lenth & Half-Normal Plots)](../notebooks/02_unreplicated_designs_and_lenth.ipynb), [Ch 04 ($2^{k-p}$ Fractions & Fold-Over)](../notebooks/04_regular_fractions_and_aliasing.ipynb), [Ch 06 (Center Points & Steepest Ascent)](../notebooks/06_centre_points_and_steepest_ascent.ipynb), [Ch 07 (Central Composite Designs)](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb), [Ch 09 (Canonical & Ridge Analysis)](../notebooks/09_canonical_and_ridge_analysis.ipynb), and synthesize everything in [Ch 19 (40-Run Reactor Capstone)](../notebooks/19_project_optimising_a_process_on_a_budget.ipynb).
2. **Pathway B — Undergraduate Engineering Statistics & Laboratory Course (~14 hours)**:
   Read [Ch 00](../notebooks/00_why_design_randomisation_and_replication.ipynb)–[Ch 04](../notebooks/04_regular_fractions_and_aliasing.ipynb), [Ch 06](../notebooks/06_centre_points_and_steepest_ascent.ipynb)–[Ch 07](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb), [Ch 12 (Random & Mixed-Effects ANOVA)](../notebooks/12_random_and_mixed_effects_anova.ipynb), [Ch 13 (Multiple Comparisons & Contrasts)](../notebooks/13_multiple_comparisons_and_contrasts.ipynb), and [Ch 17 (Power & Sample Size)](../notebooks/17_power_and_sample_size.ipynb).
3. **Pathway C — Formulation, Constrained Manufacturing & Quality Engineering (~11 hours)**:
   After [Ch 01](../notebooks/01_two_level_factorials.ipynb)–[Ch 02](../notebooks/02_unreplicated_designs_and_lenth.ipynb) and [Ch 07](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb), focus on [Ch 03 (Blocking & BIBDs)](../notebooks/03_blocking_and_confounding.ipynb), [Ch 08 (Box–Behnken & Design Comparison)](../notebooks/08_box_behnken_and_design_comparison.ipynb), [Ch 10 (Optimal Coordinate Exchange)](../notebooks/10_optimal_designs_by_exchange.ipynb), [Ch 11 (Sequential Augmentation & Fault Repair)](../notebooks/11_augmenting_designs_and_sequential_assembly.ipynb), [Ch 14 (Split-Plot Designs)](../notebooks/14_split_plot_designs.ipynb), [Ch 15 (Mixture Experiments)](../notebooks/15_mixture_experiments.ipynb), and [Ch 16 (Robust Parameter Design)](../notebooks/16_robust_parameter_design.ipynb).
4. **Pathway D — Computational Engineers & Surrogate Modeling (~7 hours)**:
   Read [Ch 00](../notebooks/00_why_design_randomisation_and_replication.ipynb), [Ch 05 (Definitive Screening & Morris Elementary Effects)](../notebooks/05_screening_designs.ipynb), [Ch 10 ($D/I/G$-Optimal Designs)](../notebooks/10_optimal_designs_by_exchange.ipynb), [Ch 18 (Latin Hypercubes, Halton & Sobol' Computer Experiments)](../notebooks/18_space_filling_designs_for_computer_experiments.ipynb), and [Ch 19 (Sequential DOE vs. GP-UCB)](../notebooks/19_project_optimising_a_process_on_a_budget.ipynb), then continue into the companion textbook [**Bayesian Optimization from Scratch in Python (`engbayesopt`)**](https://ktwyw.github.io/engbayesopt/).

---

## How Each Self-Study Chapter Is Organized

Every chapter follows the same six-step learning loop so you never encounter an unexplained black box:

1. **Learning Objectives and Engineering Context**: Concrete physical process, natural units, operational constraints, and run budget.
2. **Physical Principles and Mathematical Formulation**: Plain-language intuition first, followed by numbered equations, symbol/unit tables, and a miniature **Worked Arithmetic Example** you can check with pen and paper.
3. **Inside the Algorithm**: Minimal pure-NumPy implementation verified with `assert` checks *before* calling `engdoe`, paired with practical **Numerical and Experimental Watch-Outs**.
4. **Library Workflow and Publication Visuals**: Clean `engdoe` workflows, **step-by-step guides to reading every printed output table**, and two-panel publication figures with a **How to Read Figures 1 and 2** walkthrough.
5. **Engineering Interpretation, Failure Modes & Self-Check**: Diagnostic failure modes and three collapsible `<details>` self-check Q&A cards — try answering each before clicking to expand.
6. **Exercises & Step-by-Step Worked Solutions**: Three graded exercises (`[Verify]`, `[Diagnose]`, `[Extend]`) per chapter (`60` total), each paired with a full tutorial walkthrough in **Worked Solutions** (`solutions/00_solutions.ipynb`–`19_solutions.ipynb`).

### Running the Code Locally or in Google Colab

Every notebook runs standalone in **Google Colab** (its hidden setup cell automatically installs `engdoe` if needed) or locally in Python 3.10–3.13:

```bash
pip install "engdoe[notebooks] @ git+https://github.com/ktwyw/engdoe.git"
```

```python
from engdoe import factorial as fa, fractional as fr, models, rsm

# 1. Unreplicated 2^4 filtration pilot trial (Montgomery 2017): Lenth's PSE & active effects
mf = models.montgomery_filtration()
eff = fa.effects(mf["X"], mf["y"])
L = fa.lenth(eff["effects"][1:], eff["names"][1:])
# L["pse"] == 2.625 gal/h, ME == 6.75 gal/h -> active contrasts: ['A', 'C', 'D', 'AC', 'AD']

# 2. Screen 7 factors in 8 runs (Resolution III) and inspect 2-factor aliases
d = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
# d["aliases"]["A"][:3] == ['+BD', '+CE', '+FG']

# 3. Fit a rotatable Central Composite Design and locate the stationary yield peak
mc = models.montgomery_chemical_ccd()
ca = rsm.canonical_analysis(rsm.second_order_fit(mc["X"], mc["y"]))
# ca["nature"] == 'maximum' at coded (0.389, 0.306), predicted yield 80.21%
```

---

## Verification and Reproducibility

```{image} images/checks_overview.png
:alt: Machine-precision algebraic and solver verification residuals alongside empirical two-stratum split-plot Type-I error calibration
:width: 680px
:align: center
```

The core `engdoe` package depends on **NumPy only** (`dependencies = ["numpy>=1.24"]`). In the [Validation Report](VALIDATION.md), **206 automated checks** verify every solver against exact algebraic identities, published textbook tables (Box, Hunter & Hunter 2005; Montgomery 2017; Cornell 2002; Wu & Hamada 2021), `scipy.stats`, `scipy.stats.qmc`, and `statsmodels`. Complete derivations and citations are collected in [Notation](notation.md), [Mathematical Theory](THEORY.md), and [Bibliography](references.md).

## Companion Open Textbooks

- [**Bayesian Optimization from Scratch in Python (`engbayesopt`)**](https://ktwyw.github.io/engbayesopt/) — Sequential Gaussian-process surrogates, acquisition policies, constrained/Pareto/multi-fidelity BO, and direct comparison with RSM.
- [**Regression Analysis & Calibration (`engregress`)**](https://ktwyw.github.io/engregress/) and [**Experimental Error Analysis (`error-analysis`)**](https://ktwyw.github.io/error-analysis/) — Linear/nonlinear regression, GUM uncertainty budgets, bootstrap, and Bayesian calibration.
- [**Stochastic Processes & Uncertainty Quantification (`engstoch`)**](https://ktwyw.github.io/engstoch/) — Markov chains, Poisson processes, SDEs, and Monte Carlo variance reduction.
- [**Rheology for Engineers (`engrheo`)**](https://ktwyw.github.io/engrheo/) and the [**Computational Rheology Trilogy (`fundamentals`, `applied`, `advanced`)**](https://ktwyw.github.io/computational-rheology-fundamentals/) — Industrial viscometry, viscoelasticity, and non-Newtonian CFD.
