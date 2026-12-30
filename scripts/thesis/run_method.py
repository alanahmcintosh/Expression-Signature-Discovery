#!/usr/bin/env python3
"""Run one unadjusted DE, regression or Deconfounder task; adjusted tasks use reduced_multi."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from benchmark_sigs.utils import sanitize_binary_design

METHODS = ['DESeq2', 'limma', 'edgeR', 'Lasso', 'ElasticNet', 'Ridge', 'SVM', 'RandomForest', 'Deconfounder']

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def run(a):
    out = Path(a.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'signatures.joblib').exists():
        raise FileExistsError('This directory already has predictions; use a new output directory.')
    X = pd.read_csv(a.alts, index_col=0)
    Y = pd.read_csv(a.rna, index_col=0)
    for name, df in [('alterations', X), ('RNA', Y)]:
        if df.index.duplicated().any() or df.columns.duplicated().any():
            raise ValueError(f'Duplicate sample/feature identifiers in {name}')
    common = X.index.intersection(Y.index)
    if len(common) < 10: raise ValueError('Too few shared samples')
    X, drops = sanitize_binary_design(X.loc[common], min_group_n=a.min_group_n,
                                      min_residual_df=5, return_drop_info=True)
    if X.empty: raise ValueError('No eligible alteration predictors')
    Y = Y.loc[common].apply(pd.to_numeric, errors='raise')
    vals = Y.to_numpy()
    if not np.isfinite(vals).all() or (vals < 0).any() or not np.allclose(vals, np.rint(vals)):
        raise ValueError('RNA must contain finite, nonnegative integer-valued simulated counts')
    if vals.max() > np.iinfo(np.int32).max: raise ValueError('Counts exceed R integer range')
    Y = Y.astype(np.int64)
    X.to_csv(out/'alterations_clean.csv')
    (out/'drop_info.json').write_text(json.dumps(drops, indent=2))
    settings = {'method': a.method, 'seed': 44, 'alpha': 0.05,
                'min_group_n': a.min_group_n, 'min_residual_df': 5,
                'samples': len(X), 'genes': len(Y.columns), 'retained_alterations': list(X.columns),
                'inputs': {str(Path(p).resolve()): sha(p) for p in (a.alts, a.rna)},
                'python': platform.python_version(), 'packages': {}}
    for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib', 'pydeseq2', 'rpy2']:
        try: settings['packages'][p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError: pass
    try:
        settings['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
        settings['git_dirty'] = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True))
    except (OSError, subprocess.CalledProcessError): settings['git_commit'] = None
    (out/'settings.json').write_text(json.dumps(settings, indent=2))
    np.random.seed(44)
    if a.method in ['DESeq2', 'limma', 'edgeR']:
        if a.method == 'DESeq2':
            from benchmark_sigs.methods.supervised.deseq2 import precompute_deseq2_results as fit
            kw = {'n_cpus': a.cpus}
        elif a.method == 'limma':
            from benchmark_sigs.methods.supervised.limma import precompute_limma_voom_results as fit
            kw = {}
        else:
            from benchmark_sigs.methods.supervised.edgeR import precompute_edger_results as fit
            kw = {}
        _, sigs, status = fit(X, Y, min_group_n=a.min_group_n, return_status=True, **kw)
    else:
        from benchmark_sigs.methods.supervised.normalise import normalize_counts_log_cpm
        Z = normalize_counts_log_cpm(Y)
        if not Z.index.equals(X.index): raise ValueError('Normalisation removed samples; resolve inputs before fitting')
        if a.method == 'Deconfounder':
            from benchmark_sigs.methods.supervised.deconfounder import compute_deconfounder, get_deconfounder_signature
            fitted = compute_deconfounder(X, Z)
            sigs = {alt: get_deconfounder_signature(alt, fitted) for alt in X.columns}
        else:
            from benchmark_sigs.methods.supervised import models
            from benchmark_sigs.methods.supervised.feature_selection import signature_from_weights_for_alt
            names = {'Lasso': 'lasso', 'ElasticNet': 'elasticnet', 'Ridge': 'ridge', 'SVM': 'svm', 'RandomForest': 'rf'}
            kw = {'random_state': 44}
            if a.method in ['Lasso', 'ElasticNet', 'RandomForest']: kw['n_jobs'] = a.cpus
            W = getattr(models, 'fit_alt_to_expr_weights_' + names[a.method])(X, Z, **kw)
            joblib.dump(W, out/'weights.joblib', compress=3)
            mode = 'nonzero' if a.method in ['Lasso', 'ElasticNet'] else 'stability'
            sigs = {alt: signature_from_weights_for_alt(W, alt, mode=mode) for alt in X.columns}
        status = {alt: {'status': 'success' if sigs[alt] else 'success_empty',
                        'n_selected': len(sigs[alt]), 'n_genes_input': len(Y.columns)} for alt in X.columns}
    (out/'status.json').write_text(json.dumps(status, indent=2))
    bad = {k: v for k, v in status.items() if v['status'] not in ['success', 'success_empty']}
    if bad: raise RuntimeError(f'{len(bad)} incomplete fits; see status.json. Predictions were not packaged.')
    joblib.dump(sigs, out/'signatures.joblib', compress=3)
    joblib.dump({alt: {a.method: genes} for alt, genes in sigs.items()}, out/f'supervised_sigs_{a.method}.joblib', compress=3)
    print(f'Complete: {a.method}, {len(sigs)} alterations. Output: {out}', flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alts', required=True); p.add_argument('--rna', required=True)
    p.add_argument('--outdir', required=True); p.add_argument('--method', required=True, choices=METHODS)
    p.add_argument('--min-group-n', type=int, default=5)
    p.add_argument('--cpus', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    a = p.parse_args()
    if a.cpus < 1 or a.min_group_n < 1: p.error('cpus and min-group-n must be positive')
    try: run(a)
    except Exception as exc:
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        if not (Path(a.outdir)/'signatures.joblib').exists():
            (Path(a.outdir)/'RUN_FAILED.json').write_text(json.dumps({'error': f'{type(exc).__name__}: {exc}'}, indent=2))
        raise

if __name__ == '__main__': main()
