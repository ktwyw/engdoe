# Content, Figures, and Synthetic Course Data License (CC BY 4.0)

This repository uses a dual-license structure separating executable software from educational prose, figures, and bundled datasets:

1. **Software and Source Code (`src/engdoe/`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`)**:
   Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

2. **Original Educational Text, Rendered Notebook Outputs, Figures, and Synthetic Course Datasets (`docs/`, `notebooks/*.ipynb`, `solutions/*.ipynb`, `src/engdoe/data/*.csv`)**:
   © 2026 Yanwei Wang (School of Engineering, Nazarbayev University, Astana, Kazakhstan).
   Licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**:
   https://creativecommons.org/licenses/by/4.0/

   You are free to share (copy and redistribute the material in any medium or format) and adapt (remix, transform, and build upon the material for any purpose, even commercially), provided that appropriate credit is given to **Yanwei Wang**, a link to the license is provided, and any changes made are indicated.

## Provenance of Bundled Datasets and Third-Party Benchmark Exclusions

- **Bundled CSV logs (`src/engdoe/data/*.csv`)**: `reactor_2k4.csv`, `screening_2k7_3.csv`, `viscosity_ccd.csv`, `oven_splitplot.csv`, `coating_mixture.csv`, `robust_taguchi.csv`, and `simulator_lhs.csv` are synthetic teaching datasets (`[SYNTHETIC TEACHING DATASET]`) generated deterministically by `tools/make_course_data.py` (seed `2026`) from closed-form algebraic response simulators in `engdoe.models`. No proprietary or unpublished experimental measurements are redistributed.
- **Third-party published textbook benchmark tables (`engdoe.models`)**: The four short numerical benchmark vectors `bhh_pilot_plant` (8 values from Box, Hunter & Hunter 2005, Table 5.2), `montgomery_filtration` (16 values from Montgomery 2017, Example 6.2), `montgomery_chemical_ccd` (13 values from Montgomery 2017, Example 11.2), and `plasma_etch_one_way` (20 values from Montgomery 2017, Example 3.1) are quoted strictly for numerical verification and educational replication of classic published analyses, remain subject to the rights of their original publishers/authors credited in [`docs/references.md`](docs/references.md), and are **excluded** from the repository's CC BY 4.0 grant.
