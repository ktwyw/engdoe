"""Published textbook reference experiments with exact benchmark analyses, and synthetic response simulators.

Note on provenance: `bhh_pilot_plant` (Box, Hunter & Hunter 2005, Table 5.2) and `montgomery_filtration`,
`montgomery_chemical_ccd`, and `plasma_etch_one_way` (Montgomery 2017, Examples 6.2, 11.2, and 3.1) are
published third-party textbook benchmark tables reproduced solely for verification and teaching; see
`DATA_LICENSE.md`. Functions below the simulator divider are synthetic engineering response surfaces.

>>> from engdoe import models
>>> models.bhh_pilot_plant()["y"][:3].tolist()
[60.0, 72.0, 54.0]
"""

from __future__ import annotations

import numpy as np

from .factorial import full_factorial


def bhh_pilot_plant() -> dict:
    """Box, Hunter & Hunter's 2^3 pilot-plant example: temperature (160/180 C), concentration (20/40 %),
    catalyst (A/B); yield (%). Effects: T 23, C -5, K 1.5, TC 1.5, TK 10, CK 0, TCK 0.5."""
    return {
        "X": full_factorial(3),
        "y": np.array([60, 72, 54, 68, 52, 83, 45, 80.0]),
        "factors": ["T", "C", "K"],
        "effects": {"T": 23.0, "C": -5.0, "K": 1.5, "TC": 1.5, "TK": 10.0, "CK": 0.0, "TCK": 0.5},
        "mean": 64.25,
    }


def montgomery_filtration() -> dict:
    """Montgomery's unreplicated 2^4 pilot-plant filtration-rate experiment (temperature, pressure, formaldehyde,
    stirring; gal/h). Large effects: A 21.625, C 9.875, D 14.625, AC -18.125, AD 16.625; Lenth's PSE = 2.625."""
    y = np.array([45, 71, 48, 65, 68, 60, 80, 65, 43, 100, 45, 104, 75, 86, 70, 96.0])
    return {
        "X": full_factorial(4),
        "y": y,
        "factors": ["A", "B", "C", "D"],
        "effects": {
            "A": 21.625,
            "B": 3.125,
            "C": 9.875,
            "D": 14.625,
            "AB": 0.125,
            "AC": -18.125,
            "AD": 16.625,
            "BC": 2.375,
            "BD": -0.375,
            "CD": -1.125,
        },
        "pse": 2.625,
    }


def montgomery_chemical_ccd() -> dict:
    """Montgomery's chemical-process CCD (reaction time, temperature; yield %): rotatable with 5 centre runs."""
    X = np.array(
        [
            [-1, -1],
            [1, -1],
            [-1, 1],
            [1, 1],
            [-1.414, 0],
            [1.414, 0],
            [0, -1.414],
            [0, 1.414],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
        ],
        float,
    )
    y = np.array([76.5, 78.0, 77.0, 79.5, 75.6, 78.4, 77.0, 78.5, 79.9, 80.3, 80.0, 79.7, 79.8])
    return {
        "X": X,
        "y": y,
        "factors": ["time", "temperature"],
        "fitted": {"b0": 79.94, "b1": 0.995, "b2": 0.515, "b11": -1.376, "b22": -1.001, "b12": 0.250},
        "stationary": np.array([0.389, 0.306]),
    }


def plasma_etch_one_way() -> dict:
    """Montgomery's plasma-etching one-way experiment: RF power (160, 180, 200, 220 W), etch rate (A/min),
    5 wafer replicates per level; F = 66.80, MS_E = 333.70."""
    y = np.array(
        [[575, 542, 530, 539, 570], [565, 593, 590, 579, 610], [600, 651, 610, 637, 629], [725, 700, 715, 685, 710.0]]
    )
    return {"groups": [row for row in y], "levels": [160, 180, 200, 220], "F": 66.80, "ms_error": 333.70}


# --------------------------------------------------------------------------------------------- simulators


def reactor_yield(x, rng=None, noise: float = 1.5) -> float:
    """Synthetic four-factor batch reactor (coded -1..1: temperature, time, catalyst, stirring): yield (%) with
    a temperature x catalyst interaction, quadratic curvature in time, and additive Gaussian noise."""
    x = np.asarray(x, float)
    mu = 70.0 + 6.0 * x[0] + 3.0 * x[1] - 2.0 * x[2] + 1.0 * x[3] + 4.0 * x[0] * x[2] - 2.5 * x[1] ** 2
    return float(mu + (rng.normal(0.0, noise) if rng is not None else 0.0))


def hill_process(x, rng=None, noise: float = 0.8) -> float:
    """Synthetic two-factor process with a single global maximum of 85.0 at (2.3, -1.1) in coded units."""
    x = np.asarray(x, float)
    mu = 85.0 - 1.5 * (x[0] - 2.3) ** 2 - 2.0 * (x[1] + 1.1) ** 2 + 0.8 * (x[0] - 2.3) * (x[1] + 1.1)
    return float(mu + (rng.normal(0.0, noise) if rng is not None else 0.0))


def viscosity_surface(x, rng=None, noise: float = 3.0) -> float:
    """Synthetic three-factor polymer melt viscosity (mPa s): a saddle-shaped quadratic response surface."""
    x = np.asarray(x, float)
    mu = (
        120.0
        + 8.0 * x[0]
        - 5.0 * x[1]
        + 3.0 * x[2]
        - 6.0 * x[0] ** 2
        + 4.0 * x[1] ** 2
        - 2.0 * x[2] ** 2
        + 5.0 * x[0] * x[1]
    )
    return float(mu + (rng.normal(0.0, noise) if rng is not None else 0.0))


def simulator_5d(x) -> float:
    """Deterministic five-input computer benchmark in [0, 1]^5 (adapted from Friedman 1991): four active inputs
    (x1*x2 nonlinear interaction, x3 quadratic, x4 linear) and one strictly inert input (x5)."""
    x = np.asarray(x, float)
    return float(10.0 * np.sin(np.pi * x[0] * x[1]) + 20.0 * (x[2] - 0.5) ** 2 + 5.0 * x[3] + 0.0 * x[4])
