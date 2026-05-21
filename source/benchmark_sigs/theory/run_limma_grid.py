from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark_sigs.methods.supervised.limma import get_limma_voom_signature_binary
from benchmark_sigs.methods.supervised.multivariate import precompute_limma_voom_results_multivariate
from benchmark_sigs.theory.method_common_cached import (
    parse_args,
    iter_cached_datasets,
    make_predictors,
    save_outputs,
    base_row,
)

METHOD = "limma"


def extract_gene1(res = None):
    if res is None or "gene_1" not in res.index:
        return {"detected_z": False, "coef_z": np.nan, "pvalue_z": np.nan, "score_z": np.nan}

    row = res.loc["gene_1"]

    p_col = "padj" if "padj" in res.columns else "adj.P.Val"
    coef_col = "logFC"

    pvalue = float(row[p_col]) if pd.notna(row[p_col]) else np.nan
    coef_z = float(row[coef_col]) if pd.notna(row[coef_col]) else np.nan

    return {
        "detected_z": bool(np.isfinite(pvalue) and pvalue < 0.05),
        "coef_z": coef_z,
        "pvalue_z": pvalue,
        "score_z": -np.log10(pvalue) if np.isfinite(pvalue) and pvalue > 0 else np.inf,
    }


def fit_limma_uni(counts, X):
    res, sig = get_limma_voom_signature_binary(
        x_binary=X["z"],
        y_counts=counts,
        alt_name="z",
        alpha=0.05,
        min_group_n=3,
        normalize_method="TMM",
    )

    return extract_gene1(res)


def fit_limma_multi(counts, X):
    results, sig_genes, kept_alts, dropped_alts = precompute_limma_voom_results_multivariate(
        X_alt_df=X[["x", "z"]],
        Y_count_df=counts,
        alpha=0.05,
        min_group_n=3,
        normalize_method="TMM",
        add_intercept=True,
    )

    res = results.get("z")
    return extract_gene1(res)


def main() -> None:
    args = parse_args()
    rows = []

    for dataset_id, counts, metadata, condition in iter_cached_datasets(genes="all"):
        X = make_predictors(metadata, args.mode)

        try:
            if args.mode == "uni":
                fit = fit_limma_uni(counts, X)
            else:
                fit = fit_limma_multi(counts, X)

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