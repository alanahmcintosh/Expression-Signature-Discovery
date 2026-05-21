from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark_sigs.methods.supervised.edgeR import get_edger_signature_binary
from benchmark_sigs.methods.supervised.multivariate import get_edger_signature_binary_multivariate
from benchmark_sigs.theory.method_common_cached import (
    parse_args,
    iter_cached_datasets,
    make_predictors,
    save_outputs,
    base_row,
)

METHOD = "edger"


def extract_gene1(res = None):
    if res is None or "gene_1" not in res.index:
        return {"detected_z": False, "coef_z": np.nan, "pvalue_z": np.nan, "score_z": np.nan}

    row = res.loc["gene_1"]

    p_col = "padj" if "padj" in res.columns else "FDR"
    coef_col = "logFC"

    pvalue = float(row[p_col]) if pd.notna(row[p_col]) else np.nan
    coef_z = float(row[coef_col]) if pd.notna(row[coef_col]) else np.nan

    return {
        "detected_z": bool(np.isfinite(pvalue) and pvalue < 0.05),
        "coef_z": coef_z,
        "pvalue_z": pvalue,
        "score_z": -np.log10(pvalue) if np.isfinite(pvalue) and pvalue > 0 else np.inf,
    }


def fit_edger_uni(counts, X):
    res, sig = get_edger_signature_binary(
        x_binary=X["z"],
        y_counts=counts,
        alt_name="z",
        alpha=0.05,
        min_group_n=3,
        normalize_method="TMM",
        filter_low_expr=True,
        robust=True,
    )

    return extract_gene1(res)


def fit_edger_multi(counts, X):
    res, sig = get_edger_signature_binary_multivariate(
        x_binary=X["z"],
        X_covariates=X[["x"]],
        y_counts=counts,
        alt_name="z",
        alpha=0.05,
        min_group_n=3,
        normalize_method="TMM",
        filter_low_expr=True,
        robust=True,
        drop_constant_covariates=True,
    )

    return extract_gene1(res)


def main():
    args = parse_args()
    rows = []

    for dataset_id, counts, metadata, condition in iter_cached_datasets(genes="all"):
        X = make_predictors(metadata, args.mode)

        try:
            if args.mode == "uni":
                fit = fit_edger_uni(counts, X)
            else:
                fit = fit_edger_multi(counts, X)

            status = "ok"
            error = ""

        except Exception as e:
            fit = {"detected_z": np.nan, "coef_z": np.nan, "pvalue_z": np.nan, "score_z": np.nan}
            status = "failed"
            error = repr(e)

        rows.append({**base_row(METHOD, args.mode, dataset_id, condition), **fit, "status": status, "error": error})

    save_outputs(METHOD, args.mode, rows)


if __name__ == "__main__":
    main()