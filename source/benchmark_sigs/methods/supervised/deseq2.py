from __future__ import annotations

import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats


def get_deseq2_signature_binary(
    x_binary,
    y_counts,
    alt_name,
    n_cpus=4,
    alpha=0.05,
    min_group_n=3,
):
    """
    Run DESeq2 for one binary alteration only.
    x_binary: pd.Series indexed by sample, values 0/1
    y_counts: pd.DataFrame samples x genes, raw integer counts
    alt_name: name of the alteration
    """
    x_binary = x_binary.loc[y_counts.index].astype(int)
    counts = y_counts.astype(int)

    n0 = (x_binary == 0).sum()
    n1 = (x_binary == 1).sum()
    if n0 < min_group_n or n1 < min_group_n:
        return None, []

    metadata = pd.DataFrame(
        {alt_name: pd.Categorical(x_binary.astype(str), categories=["0", "1"])},
        index=counts.index,
    )

    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design_factors=[alt_name],
        ref_level=[alt_name, "0"],
        refit_cooks=False,
        n_cpus=n_cpus,
    )
    dds.deseq2()

    deseq_alt = alt_name.replace("_", "-")
    stat_res = DeseqStats(
        dds,
        contrast=[deseq_alt, "1", "0"],
        alpha=alpha,
        quiet=True,
    )
    stat_res.summary()

    res = stat_res.results_df.copy()
    sig = res.loc[res["padj"].notna() & (res["padj"] < alpha)]
    return res, sig.index.tolist()


def precompute_deseq2_results(
    X_alt_df,
    Y_count_df,
    n_cpus=4,
    alpha=0.05,
    min_group_n=5,
    return_status=False,
    fail_on_error=False,
):
    """Fit each alteration; optionally return explicit per-fit status as a third item."""
    from .result_status import precompute_binary_with_status
    return precompute_binary_with_status(X_alt_df, Y_count_df, get_deseq2_signature_binary, alpha=alpha, min_group_n=min_group_n, return_status=return_status, fail_on_error=fail_on_error, n_cpus=n_cpus)
