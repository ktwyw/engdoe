# Changelog

All notable changes to `engdoe` are documented in this file.

## [1.1.0] - 2026-12-14

### Added
- **Self-Study Online Book Front Matter & Guided Derivations (`docs/intro.md`, `docs/notation.md`, `docs/THEORY.md`, `docs/VALIDATION.md`, `docs/references.md`)**:
  - Expanded `docs/intro.md` into a full self-study onboarding guide with a plain-English DoE primer, worked natural-to-coded coordinate conversion table, 7-concept experimental glossary, Mermaid problem-selection flowchart, 4 structured self-study pathways, and Google Colab / local quick-start instructions.
  - Added factor-of-2 convention callouts ($\tau_j = 2\beta_j$ and $B_{ij} = \frac{1}{2}\beta_{ij}$) and plain-language experimental meanings across `docs/notation.md`.
  - Expanded `docs/THEORY.md` into a Parts I–V guided derivation companion showing physical motivation and intermediate algebraic bridges for every major theorem, and expanded `docs/references.md` to 87 verified primary sources.
- **Self-Study Pedagogical Expansion Across All 40 Notebooks (`lessons/00_*.py`–`19_*.py` and `solution_lessons/00_solutions.py`–`19_solutions.py`)**:
  - Added plain-English intuition boxes, written-out miniature sign/matrix tables before group/matrix abstractions, method-selection tables, and step-by-step *"Reading the Output Table"* guides below printed diagnostics across all 20 chapters.
  - Upgraded all 20 worked-solution notebooks into ~1,500–2,100-word self-study tutorials with explicit problem restatements, numbered derivation steps, annotated code, output walkthroughs, and two-panel figure guides.
- **Automated MyST HTML Math & Unit Hygiene Guards (`tools/check_notebooks.py`)**: Added regression checks forbidding raw `$...$` inside HTML `<summary>` elements and missing leading spaces inside `\text{ ...}` units.

### Fixed
- **MyST HTML Rendering & Prose-to-Output Numerical Synchronization**: Eliminated raw `$...$` in `<summary>` tags across Chapters 15–19, unified Title Case headers and clickable prerequisite links, reconciled every chapter and solution prose number with live executed outputs, aligned physical factor labels for `screening_2k7_3.csv` across Chapters 04 and 05, and refined legend boxes, label offsets, and MathText typography across chapter and solution figures.
- **Core Library & Dataset Polish**:
  - `coating_mixture.csv` (`tools/make_course_data.py`): Closed all 11 non-fault blends to `1.000` exactly (fixing 3-decimal rounding `0.999` on Blend 5 while preserving the documented `0.980` weighing slip on Blend 7).
  - `robustdesign.py`: Stored slice-indexed coefficient sub-arrays (`b0`, `b_control`, `B_control`, `gamma_noise`, `Delta_cn`) in `response_model` for exact lookup in `transmitted_variance`.
  - `rsm.py`, `fractional.py`, `anova.py`, `optimal.py`, `mixture.py`: Added singular-$\mathbf{B}$ `LinAlgError` guard in `canonical_analysis`, case-insensitive validated factor indexing in `fold_over`/`projection`, clean blank formatting for 0-df mean squares in `anova.table`, and accurate `i_criterion`/`mixture.fit` docstrings.

## [1.0.0] - 2026-12-14

### Added
- **Interactive MyST Companion Book (`myst.yml`, `.github/workflows/book.yml`)**: Deployed 45-page Jupyter Book 2 companion site at `https://ktwyw.github.io/engdoe/` including `docs/intro.md`, `docs/notation.md`, `docs/THEORY.md`, `docs/VALIDATION.md`, and `docs/references.md` (61 primary references with DOIs).
- **Publication Plotting Module (`src/engdoe/plotting.py`)**: Lazy-loaded via `importlib.import_module` in `engdoe.__init__` so pure-NumPy wheels remain dependency-free (`dependencies = ["numpy>=1.24"]`); provides the 14-stop Josey et al. (*Nature* 2024) palette, 4-spine boxed axes, 4-side inward ticks, and `panel_label`.
- **New Statistical & Diagnostic Methods**:
  - `analysis.box_meyer_posteriors`: Box & Meyer (1986) Bayesian active-effect posterior probabilities.
  - `linmod.fit` & `analysis.residual_diagnostics`: Allen's leave-one-out `press` and `r2_pred`, `aic`/`aicc`/`bic`, externally studentized residuals, Cook's distance, and raw-residual Durbin–Watson.
  - `screening.morris`: Morris (1991) randomized OAT elementary-effects global sensitivity screening.
  - `blocking.bibd_anova` and reduced catalog BIBDs (including the 7-block Fano plane).
  - `anova.satterthwaite`, `anova.holm`, and `anova.scheffe`.
  - `robustdesign.orthogonal_array`: Centered symmetric Taguchi arrays `L4, L8, L9, L12, L16, L18, L27`.
  - `optimal.g_efficiency`: Kiefer–Wolfowitz $G$-efficiency $p / \max_{\mathbf{x}} \operatorname{SPV}(\mathbf{x})$.
- **Modular 40-Notebook Curriculum (`lessons/` + `solution_lessons/`)**: Expanded all 20 chapters (~2,500+ words/chapter, numbered `\tag` display equations, coded-vs-natural unit tables, hand-checked worked examples, pre-library *Inside the Algorithm* derivations with `assert` verification, 40 two-panel publication figures, `<details>` self-check cards, and `[Verify]`/`[Diagnose]`/`[Extend]` exercises) and all 20 worked-solution notebooks (complete mathematical derivations and 20 diagnostic figures).
- **Dual Licensing & CI Isolation (`DATA_LICENSE.md`, `.github/workflows/tests.yml`)**: Added CC BY 4.0 content/synthetic-data license (explicitly excluding third-party quoted BHH and Montgomery benchmark vectors), `[SYNTHETIC TEACHING DATASET]` provenance headers across all 7 CSVs, and a clean-venv `minimal-wheel` CI isolation job.

### Fixed
- `special.py`: Fixed catastrophic truncation in `ncf_cdf` for large noncentrality $\lambda > 400$ via outward summation from the Poisson mode; added dynamic upper-bracket doubling in `studentized_range_ppf`, `t_ppf`, `f_ppf`, and `chi2_ppf`; eliminated upper-tail cancellation in `t_sf`; and regularized `nct_cdf` for fractional $\nu < 1$.
- `linmod.py` & `sequential.py`: Added SVD rank verification (preventing silent numerical garbage on collinear matrices), exact $\mathbf{1} \in \operatorname{col}(\mathbf{X})$ detection for no-intercept vs. Scheffé mixture models, and D-optimal RSM design selection in `sequential.budgeted_strategy` when remaining budget is smaller than a full CCD.
- `rsm.py`: Rewrote `ridge_analysis` via exact spectral secular root-finding (fixing $R = 0$, large/small gradient brackets, and Hoerl–Draper degenerate boundary eigenmodes) and implemented exact Box & Behnken (1960) $2^3$-block designs for $k = 6$ and rotatable $k = 7$.
- `optimal.py`: Included run-count factor $N$ in `i_criterion` (evaluated analytically via exact box moment matrix $\mathbf{W}$) and `g_criterion` (augmented with boundary vertices), and added ridge-regularized warm-up in `coordinate_exchange` for singular initial starts.
- `mixture.py`: Implemented Piepel (1988) active-bound convex-polytope face detection in `face_centroids` (eliminating interior diagonal chord midpoints), bound-feasibility checks in `extreme_vertices`, `"full_cubic"` Scheffé terms, and pure-vertex guards in `cox_trace`.
- `fractional.py`, `screening.py`, `factorial.py`, `anova.py`, `blocking.py`, `power.py`, `robustdesign.py`, `spacefilling.py`: Fixed descending-length generator search (`runs_needed(9, 4) == 32`), full $3 \le k \le 24$ DSD coverage, `replicated_effects` grand-mean CI width, `lenth` zero-PSE handling, cell-balance checks in `two_way`/`nested`/`split_plot_anova`, dynamic `halton` primes for $k > 15$, and `CITATION.cff` / `models.simulator_5d` metadata.

## [0.1.0] - 2026-11-20

- Initial pure-NumPy prototype of `engdoe` with 20 course notebooks and 20 solution notebooks.
