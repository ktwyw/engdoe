# Course notebooks

Twenty executed notebooks on the design and analysis of experiments. Every notebook states its learning
objectives, prerequisites and study time, rebuilds a key algorithm in plain Python ("Inside the algorithm",
checked against the library), and ends with exercises including an "Implement it yourself" task; worked
solutions are in [`../solutions`](../solutions).

| # | Notebook | Time |
|---|---|---|
| 00 | Why design? Randomisation, replication and the OFAT trap | 60 min |
| 01 | Two-level factorial designs | 75 min |
| 02 | Unreplicated designs: half-normal plots and Lenth's method | 60 min |
| 03 | Blocking and confounding | 60 min |
| 04 | Fractional factorials: generators, aliases and resolution | 75 min |
| 05 | Screening designs | 60 min |
| 06 | Centre points, curvature and steepest ascent | 60 min |
| 07 | Central composite designs and the second-order model | 75 min |
| 08 | Box-Behnken designs and design comparison | 60 min |
| 09 | Canonical and ridge analysis | 60 min |
| 10 | Optimal designs by coordinate exchange | 75 min |
| 11 | Augmenting designs | 60 min |
| 12 | ANOVA with random and mixed effects | 60 min |
| 13 | Multiple comparisons and contrasts | 60 min |
| 14 | Split-plot designs | 60 min |
| 15 | Mixture experiments | 60 min |
| 16 | Robust parameter design | 60 min |
| 17 | Power and sample size | 45 min |
| 18 | Space-filling designs for computer experiments | 60 min |
| 19 | Project: optimising a reactor on a budget of 40 runs | 4 h |

**Suggested order:** why design and the factorial core (00-02), reducing the cost of experiments (03-05),
climbing and modelling a response surface (06-09), computing designs (10-11), the analysis of structured
experiments (12-14), special designs (15-18), and the project (19).

The notebooks are generated from `build_notebooks.py` (`python notebooks/build_notebooks.py` rebuilds and
executes them; pass notebook numbers to rebuild only some). They open in Google Colab, where the first cell
installs `engdoe` from GitHub.
