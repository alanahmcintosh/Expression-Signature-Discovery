"""Supervised methods; optional R/PyDESeq2 dependencies load only when requested."""
from importlib import import_module
from .normalise import normalize_counts_log_cpm
from .feature_selection import select_features_by_stability
from .models import (fit_alt_to_expr_weights_lasso, fit_alt_to_expr_weights_elasticnet,
    fit_alt_to_expr_weights_ridge, fit_alt_to_expr_weights_svm, fit_alt_to_expr_weights_rf)

_LAZY = {
    "get_deseq2_signature_binary": "deseq2", "precompute_deseq2_results": "deseq2",
    "get_limma_voom_signature_binary": "limma", "precompute_limma_voom_results": "limma",
    "get_edger_signature_binary": "edgeR", "precompute_edger_results": "edgeR",
    "precompute_limma_voom_results_multivariate": "multivariate",
    "precompute_edger_results_multivariate": "multivariate",
    "precompute_supervised_weights": "wrappers", "create_supervised_signatures": "wrappers",
}
__all__ = ["normalize_counts_log_cpm", "select_features_by_stability",
    "fit_alt_to_expr_weights_lasso", "fit_alt_to_expr_weights_elasticnet",
    "fit_alt_to_expr_weights_ridge", "fit_alt_to_expr_weights_svm", "fit_alt_to_expr_weights_rf", *_LAZY]

def __getattr__(name):
    if name not in _LAZY:
        raise AttributeError(name)
    value = getattr(import_module(f".{_LAZY[name]}", __name__), name)
    globals()[name] = value
    return value
