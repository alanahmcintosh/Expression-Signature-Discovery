from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd


DATASET_DIR = Path("simulated_datasets")
DATASET_DIR.mkdir(exist_ok=True)

P_GRID = {
    "low": [0.0, 0.1],
    "medium": [0.2, 0.4],
    "high": [0.4, 0.6],
    "very_high": [0.6, 1.0],
}

Q_GRID = {
    "low": [0.0, 0.1],
    "medium": [0.2, 0.4],
    "high": [0.4, 0.6],
    "very_high": [0.6, 1.0],
}

LOG_FC_GRID = {
    "low": [1.0, 1.25, 1.5],
    "medium": [1.5, 1.75, 2.0],
    "high": [2.0, 3.0, 5.0],
}

DISPERSION_GRID = {
    "low": 0.1,
    "medium": 0.5,
    "high": 0.9,
}

N_GRID = {
    "low": 6,
    "medium": 50,
    "high": 200,
}


def sample_range(values, rng):
    return float(rng.uniform(values[0], values[1]))


def generate_conditions(seed= 1):
    rng = np.random.default_rng(seed)
    conditions = []

    for p_level, p_range in P_GRID.items():
        for q_level, q_range in Q_GRID.items():
            for fc_level, fc_range in LOG_FC_GRID.items():
                for dispersion_level, dispersion in DISPERSION_GRID.items():
                    for n_level, n_per_group in N_GRID.items():

                        p = sample_range(p_range, rng)
                        q = sample_range(q_range, rng)

                        # Avoid guaranteed non-estimable / perfectly collinear conditions.
                        if abs(p - q) >= 0.999:
                            continue

                        log_fc_x = sample_range(fc_range, rng)

                        conditions.append(
                            {
                                "p": p,
                                "q": q,
                                "p_minus_q": p - q,
                                "abs_p_minus_q": abs(p - q),
                                "log_fc_x": log_fc_x,
                                "dispersion": float(dispersion),
                                "n_per_group": int(n_per_group),
                                "p_level": p_level,
                                "q_level": q_level,
                                "fc_level": fc_level,
                                "dispersion_level": dispersion_level,
                                "n_level": n_level,
                            }
                        )

    return conditions


def load_dataset(dataset_dir, genes = "all"):
    metadata = pd.read_csv(dataset_dir / "metadata.csv")

    if genes == "gene_1":
        counts = pd.read_parquet(dataset_dir / "counts.parquet", columns=["gene_1"])
    else:
        counts = pd.read_parquet(dataset_dir / "counts.parquet")

    with open(dataset_dir / "condition.json") as f:
        condition = json.load(f)

    return counts, metadata, condition