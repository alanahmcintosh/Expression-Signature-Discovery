from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from benchmark_sigs.theory.method_common_cached import (
    parse_args,
    iter_cached_datasets,
    make_predictors,
    save_outputs,
    base_row,
)

METHOD = "nb_glm"


def fit_nb_glm(counts, X, dispersion):
    y = counts["gene_1"].to_numpy(dtype=float)
    X_design = sm.add_constant(X.astype(float), has_constant="add")

    model = sm.GLM(
        y,
        X_design,
        family=sm.families.NegativeBinomial(alpha=dispersion),
    )
    res = model.fit()

    z_idx = list(X_design.columns).index("z")
    coef_z = float(res.params[z_idx])
    pvalue_z = float(res.pvalues[z_idx])

    return {
        "detected_z": bool(np.isfinite(pvalue_z) and pvalue_z < 0.05),
        "coef_z": coef_z,
        "pvalue_z": pvalue_z,
        "score_z": -np.log10(pvalue_z) if pvalue_z > 0 else np.inf,
    }


def main():
    args = parse_args()
    rows = []

    for dataset_id, counts, metadata, condition in iter_cached_datasets(genes="gene_1"):
        X = make_predictors(metadata, args.mode)

        try:
            fit = fit_nb_glm(counts, X, condition["dispersion"])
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