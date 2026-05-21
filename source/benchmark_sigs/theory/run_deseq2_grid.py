from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark_sigs.methods.supervised.deseq2 import get_deseq2_signature_binary
from benchmark_sigs.theory.method_common_cached import (
    parse_args,
    iter_cached_datasets,
    make_predictors,
    save_outputs,
    base_row,
)

METHOD = "deseq2"


def fit_deseq2_uni(counts, X):
    res, sig = get_deseq2_signature_binary(
        x_binary=X["z"],
        y_counts=counts,
        alt_name="z",
        n_cpus=1,
        alpha=0.05,
        min_group_n=3,
    )

    if res is None or "gene_1" not in res.index:
        return {"detected_z": False, "coef_z": np.nan, "pvalue_z": np.nan, "score_z": np.nan}

    row = res.loc["gene_1"]
    pvalue = float(row["padj"]) if pd.notna(row["padj"]) else np.nan
    coef_z = float(row["log2FoldChange"]) if pd.notna(row["log2FoldChange"]) else np.nan

    return {
        "detected_z": bool(np.isfinite(pvalue) and pvalue < 0.05),
        "coef_z": coef_z,
        "pvalue_z": pvalue,
        "score_z": -np.log10(pvalue) if np.isfinite(pvalue) and pvalue > 0 else np.inf,
    }


def fit_deseq2_multi(counts: pd.DataFrame, X: pd.DataFrame) -> dict:
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    counts = counts.copy().astype(int)
    counts.index = [f"S{i}" for i in range(counts.shape[0])]

    metadata = X.copy()
    metadata.index = counts.index

    metadata["x"] = pd.Categorical(metadata["x"].astype(str), categories=["0", "1"])
    metadata["z"] = pd.Categorical(metadata["z"].astype(str), categories=["0", "1"])

    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design_factors=["x", "z"],
        refit_cooks=False,
        n_cpus=1,
    )

    dds.deseq2()

    stat_res = DeseqStats(
        dds,
        contrast=["z", "1", "0"],
        alpha=0.05,
        quiet=True,
    )

    stat_res.summary()
    res = stat_res.results_df.copy()

    if "gene_1" not in res.index:
        return {"detected_z": False, "coef_z": np.nan, "pvalue_z": np.nan, "score_z": np.nan}

    row = res.loc["gene_1"]
    pvalue = float(row["padj"]) if pd.notna(row["padj"]) else np.nan
    coef_z = float(row["log2FoldChange"]) if pd.notna(row["log2FoldChange"]) else np.nan

    return {
        "detected_z": bool(np.isfinite(pvalue) and pvalue < 0.05),
        "coef_z": coef_z,
        "pvalue_z": pvalue,
        "score_z": -np.log10(pvalue) if np.isfinite(pvalue) and pvalue > 0 else np.inf,
    }


def main():
    args = parse_args()
    rows = []

    for dataset_id, counts, metadata, condition in iter_cached_datasets(genes="all"):
        X = make_predictors(metadata, args.mode)

        try:
            if args.mode == "uni":
                fit = fit_deseq2_uni(counts, X)
            else:
                fit = fit_deseq2_multi(counts, X)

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