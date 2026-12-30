#!/usr/bin/env python3
"""Prepare fixed, reproducible target-specific covariates for both DE methods."""
import argparse, json, os, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark_sigs.utils import sanitize_binary_design

p=argparse.ArgumentParser()
p.add_argument('--dataset', required=True, choices=['ALL','AML','COAD','IBC','OV'])
p.add_argument('--input-dir', required=True)
p.add_argument('--work-root', default=str(Path.home()/'reduced_multi_results'))
p.add_argument('--max-covariates', type=int, default=5)
p.add_argument('--min-group-n', type=int, default=5)
a=p.parse_args()
if a.max_covariates < 0: p.error('max-covariates must be >= 0')
root=Path(a.work_root).expanduser().resolve()/a.dataset
root.mkdir(parents=True, exist_ok=True)
if (root/'manifest.json').exists():
    raise FileExistsError('A manifest already exists here. Resume its chunk jobs or use a new work-root; do not mix checkpoints with new inputs.')
X=pd.read_csv(Path(a.input_dir)/f'alterations_{a.dataset}.csv',index_col=0)
Y=pd.read_csv(Path(a.input_dir)/f'rna_simulated_{a.dataset}.csv',index_col=0)
common=X.index.intersection(Y.index)
if len(common)<10: raise ValueError('Too few matching sample IDs')
X=sanitize_binary_design(X.loc[common],min_group_n=a.min_group_n)
Y=Y.loc[common]
if X.empty or not len(X.columns): raise ValueError('No eligible alterations')
if X.columns.duplicated().any() or Y.columns.duplicated().any(): raise ValueError('Duplicate alterations or gene names')
if X.index.duplicated().any() or Y.index.duplicated().any(): raise ValueError('Duplicate sample IDs')
X=X.apply(pd.to_numeric,errors='raise').astype(int)
if not X.isin([0,1]).all().all(): raise ValueError('Non-binary alteration after sanitisation')
Y=Y.apply(pd.to_numeric,errors='raise')
if Y.isna().any().any() or (Y.to_numpy()<0).any(): raise ValueError('Invalid RNA counts')
if not np.allclose(Y.to_numpy(), np.rint(Y.to_numpy())): raise ValueError('RNA values are not integer counts')
Y=Y.astype(np.int64)
if X.columns.astype(str).str.contains('\t|\n').any() or Y.columns.astype(str).str.contains('\t|\n').any(): raise ValueError('Unsupported tabs/newlines in column names')
# Pairwise phi correlation for binary variables. Select covariates based ONLY on X.
A=X.to_numpy(dtype=float)
cor=np.corrcoef(A,rowvar=False)
cor=np.nan_to_num(cor,nan=0.0)
manifest=[]
for i,target in enumerate(X.columns):
    candidates=sorted((j for j in range(X.shape[1]) if j!=i),key=lambda j:(-abs(cor[i,j]),str(X.columns[j])))
    chosen=[]
    design=np.column_stack([np.ones(len(X)),A[:,i]])
    rank=np.linalg.matrix_rank(design)
    for j in candidates:
        if len(chosen)>=a.max_covariates: break
        potential=np.column_stack([design,A[:,j]])
        newrank=np.linalg.matrix_rank(potential)
        if newrank>rank:
            chosen.append(str(X.columns[j])); design=potential; rank=newrank
    manifest.append({'target':str(target),'covariates':chosen,'n_covariates':len(chosen), 'target_n1':int(A[:,i].sum())})
X.to_csv(root/'alterations_clean.csv',index_label='sample')
Y.to_csv(root/'counts_samples_by_genes.csv',index_label='sample')
with open(root/'manifest.json','w') as f:json.dump(manifest,f,indent=2)
with open(root/'settings.json','w') as f:json.dump({'dataset':a.dataset,'max_covariates':a.max_covariates,'min_group_n':a.min_group_n,'samples':len(X),'genes':Y.shape[1],'targets':len(X.columns),'selection':'top |phi| by target, greedy full-rank, based only on alteration matrix'},f,indent=2)
with open(root/'input_hashes.json','w') as f:
    json.dump({name: hashlib.sha256((Path(a.input_dir)/name).read_bytes()).hexdigest()
               for name in [f'alterations_{a.dataset}.csv',f'rna_simulated_{a.dataset}.csv']},f,indent=2)
print(f'[PREP] {a.dataset}: samples={len(X)}, genes={Y.shape[1]}, targets={len(manifest)}',flush=True)
print(f'[PREP] work={root}',flush=True)
print('[PREP] First 3:',[(x['target'],x['covariates']) for x in manifest[:3]],flush=True)
