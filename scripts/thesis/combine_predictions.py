#!/usr/bin/env python3
"""Combine explicit method files, rejecting absent/failed predictions."""
import argparse, hashlib, json
from pathlib import Path
import joblib
import pandas as pd

METHODS = ['DESeq2', 'limma', 'LimmaMulti', 'edgeR', 'edgeRMulti', 'Deconfounder',
           'Lasso', 'Ridge', 'ElasticNet', 'SVM', 'RandomForest']
SUCCESS = {'success', 'success_empty'}

def normalise(obj, method, expected):
    if not isinstance(obj, dict): raise ValueError(f'{method}: expected a dictionary')
    if method in obj and isinstance(obj[method], dict): obj = obj[method]
    result = {}
    for alt in expected:
        if alt not in obj: raise ValueError(f'{method}: missing prediction for {alt}')
        genes = obj[alt]
        if isinstance(genes, dict):
            if method not in genes: raise ValueError(f'{method}/{alt}: missing method key')
            genes = genes[method]
        if not isinstance(genes, (list, tuple, set)): raise ValueError(f'{method}/{alt}: expected a gene list, including [] for successful empty results')
        result[alt] = sorted(set(map(str, genes)))
    return result

def combine(inputs, expected, *, allow_unverified=False, gene_universe=None):
    if set(inputs) != set(METHODS):
        raise ValueError(f'Provide exactly eleven method labels; missing={sorted(set(METHODS)-set(inputs))}, extra={sorted(set(inputs)-set(METHODS))}')
    if not expected or len(set(expected)) != len(expected): raise ValueError('Expected alteration list is empty or duplicated')
    bundle = {a: {} for a in expected}; provenance = {}
    for method in METHODS:
        spec = inputs[method]
        if isinstance(spec, str): spec = {'file': spec}
        path = Path(spec['file']).expanduser().resolve()
        obj = joblib.load(path)  # Only load trusted files produced by your analysis.
        sigs = normalise(obj, method, expected)
        status_path = spec.get('status')
        if status_path:
            statuses = json.loads(Path(status_path).expanduser().read_text())
            bad = [a for a in expected if statuses.get(a, {}).get('status') not in SUCCESS]
            if bad: raise ValueError(f'{method}: missing/failed status for {bad[:10]}')
        elif not allow_unverified:
            raise ValueError(f'{method}: status file required. Existing historical outputs need --allow-unverified-existing after checking original diagnostics/logs.')
        for alt, genes in sigs.items():
            if gene_universe is not None and not set(genes).issubset(gene_universe):
                raise ValueError(f'{method}/{alt}: genes outside the RNA universe')
            bundle[alt][method] = genes
        provenance[method] = {'file': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'status_verified': bool(status_path), 'n_alterations': len(sigs)}
    return bundle, provenance

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', required=True, help='JSON map of eleven method labels to file/status paths')
    p.add_argument('--expected-alts', required=True, help='Retained alterations_clean.csv from the same run')
    p.add_argument('--rna', required=True, help='Matching RNA CSV, used to validate gene identifiers')
    p.add_argument('--output', required=True)
    p.add_argument('--allow-unverified-existing', action='store_true')
    a = p.parse_args(); out = Path(a.output)
    if out.exists(): raise FileExistsError('Use a new output filename; existing predictions are preserved')
    inputs = json.loads(Path(a.inputs).read_text())
    expected = list(pd.read_csv(a.expected_alts, index_col=0, nrows=0).columns.astype(str))
    genes = set(pd.read_csv(a.rna, index_col=0, nrows=0).columns.astype(str))
    bundle, provenance = combine(inputs, expected, allow_unverified=a.allow_unverified_existing, gene_universe=genes)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    out.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2))
    print(f'Combined {len(expected)} alterations × {len(METHODS)} methods: {out}')

if __name__ == '__main__': main()
