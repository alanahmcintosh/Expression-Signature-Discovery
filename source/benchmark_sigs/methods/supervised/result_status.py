"""Per-alteration status without conflating failed and successfully empty fits."""
import pandas as pd


def precompute_binary_with_status(X, Y, fit_one, *, alpha=0.05, min_group_n=5,
                                 return_status=False, fail_on_error=False, **fit_kwargs):
    X = X.loc[Y.index]
    results, signatures, status = {}, {}, {}
    for alt in X.columns:
        try:
            x = pd.to_numeric(X[alt], errors="raise").astype(int)
            n0, n1 = int((x == 0).sum()), int((x == 1).sum())
            if not x.isin([0, 1]).all():
                raise ValueError("Alteration must contain only zero/one indicators")
            if min(n0, n1) < min_group_n:
                results[alt], signatures[alt] = None, []
                status[alt] = {"status": "skipped_group_size", "n0": n0, "n1": n1,
                               "n_tested": 0, "n_selected": 0}
                continue
            res, sig = fit_one(x_binary=X[alt], y_counts=Y, alt_name=alt,
                              alpha=alpha, min_group_n=min_group_n, **fit_kwargs)
            results[alt], signatures[alt] = res, list(sig)
            status[alt] = {"status": "no_tested_genes" if res is None or len(res) == 0
                           else ("success" if len(sig) else "success_empty"),
                           "n0": n0, "n1": n1,
                           "n_tested": 0 if res is None else len(res), "n_selected": len(sig)}
        except Exception as exc:
            results[alt], signatures[alt] = None, []
            status[alt] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            if fail_on_error:
                raise RuntimeError(f"Fit failed for {alt}: {exc}") from exc
            print(f"Failed {fit_one.__name__} for {alt}: {exc}", flush=True)
    return (results, signatures, status) if return_status else (results, signatures)
