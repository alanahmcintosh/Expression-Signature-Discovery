from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from benchmark_sigs.theory.dataset_utils import DATASET_DIR, load_dataset


RESULT_DIR = Path("nb_method_detection_results")
RESULT_DIR.mkdir(exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["uni", "multi"], required=True)
    parser.add_argument("--genes", choices=["all", "gene_1"], default="all")
    return parser.parse_args()


def make_predictors(metadata, mode):
    if mode == "uni":
        return metadata[["z"]].copy()

    if mode == "multi":
        return metadata[["x", "z"]].copy()

    raise ValueError(f"Unknown mode: {mode}")


def iter_cached_datasets(genes):
    for dataset_dir in sorted(DATASET_DIR.glob("dataset_*")):
        counts, metadata, condition = load_dataset(dataset_dir, genes=genes)
        yield dataset_dir.name, counts, metadata, condition

def save_outputs(method, mode, rows):
    raw = pd.DataFrame(rows)

    raw_path = RESULT_DIR / f"{method}_{mode}_raw.csv"
    summary_path = RESULT_DIR / f"{method}_{mode}_summary.csv"

    raw.to_csv(raw_path, index=False)

    # Force numeric values before summary calculations
    raw["detected_z"] = pd.to_numeric(raw["detected_z"], errors="coerce")
    raw["coef_z"] = pd.to_numeric(raw["coef_z"], errors="coerce")
    raw["pvalue_z"] = pd.to_numeric(raw["pvalue_z"], errors="coerce")

    group_cols = [
        "method",
        "mode",
        "p_level",
        "q_level",
        "fc_level",
        "dispersion_level",
        "n_level",
        "p",
        "q",
        "p_minus_q",
        "abs_p_minus_q",
        "log_fc_x",
        "dispersion",
        "n_per_group",
    ]

    summary = (
        raw.groupby(group_cols, as_index=False)
        .agg(
            n_datasets=("detected_z", "size"),
            n_valid=("detected_z", "count"),
            n_detected_z=("detected_z", "sum"),
            false_positive_rate=("detected_z", "mean"),
            mean_coef_z=("coef_z", "mean"),
            mean_pvalue_z=("pvalue_z", "mean"),
        )
    )

    summary["false_positive_rate"] = pd.to_numeric(
        summary["false_positive_rate"],
        errors="coerce",
    )

    summary["n_valid"] = pd.to_numeric(
        summary["n_valid"],
        errors="coerce",
    )

    # Binomial SE, using n_valid not total size
    fp = summary["false_positive_rate"].astype(float)
    n = summary["n_valid"].astype(float)

    summary["fp_se"] = np.sqrt(
        (fp * (1 - fp) / n).replace([np.inf, -np.inf], np.nan)
    )

    summary["fp_ci95"] = 1.96 * summary["fp_se"]
    summary["fp_ci95_low"] = (summary["false_positive_rate"] - summary["fp_ci95"]).clip(lower=0)
    summary["fp_ci95_high"] = (summary["false_positive_rate"] + summary["fp_ci95"]).clip(upper=1)

    summary.to_csv(summary_path, index=False)

    print(f"Saved raw: {raw_path}")
    print(f"Saved summary: {summary_path}")


def base_row(method, mode, dataset_id, condition):
    return {
        "method": method,
        "mode": mode,
        "dataset_id": dataset_id,
        **condition,
    }