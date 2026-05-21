from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark_sigs.methods.supervised.models import fit_alt_to_expr_weights_randomforest
from benchmark_sigs.theory.method_common_cached import (
    parse_args,
    iter_cached_datasets,
    make_predictors,
    save_outputs,
    base_row,
)

METHOD = "randomforest"
RF_THRESHOLD = 0.01


def get_weight_z_gene1(weights):
    if "z" in weights.index and "gene_1" in weights.columns:
        return float(weights.loc["z", "gene_1"])

    if "gene_1" in weights.index and "z" in weights.columns:
        return float(weights.loc["gene_1", "z"])

    raise KeyError("Could not find z/gene_1 in weights.")


def fit_randomforest(counts, X):
    Y = np.log1p(counts[["gene_1"]].copy())

    weights = fit_alt_to_expr_weights_randomforest(
        X_alt=X.astype(float),
        Y_expr=Y,
    )

    importance_z = get_weight_z_gene1(weights)

    return {
        "detected_z": bool(importance_z > RF_THRESHOLD),
        "coef_z": np.nan,
        "pvalue_z": np.nan,
        "score_z": importance_z,
        "importance_z": importance_z,
    }


def main():
    args = parse_args()
    rows = []

    for dataset_id, counts, metadata, condition in iter_cached_datasets(genes="gene_1"):
        X = make_predictors(metadata, args.mode)

        try:
            fit = fit_randomforest(counts, X)
            status = "ok"
            error = ""
        except Exception as e:
            fit = {
                "detected_z": np.nan,
                "coef_z": np.nan,
                "pvalue_z": np.nan,
                "score_z": np.nan,
                "importance_z": np.nan,
            }
            status = "failed"
            error = repr(e)

        rows.append(
            {
                **base_row(METHOD, args.mode, dataset_id, condition),
                **fit,
                "status": status,
                "error": error,
            }
        )

    save_outputs(METHOD, args.mode, rows)


if __name__ == "__main__":
    main()