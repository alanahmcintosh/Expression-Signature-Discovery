#!/usr/bin/env python3
"""Evaluate five cohort folders using the thesis defaults and equal-cohort summaries."""
import argparse
from pathlib import Path
import pandas as pd
from benchmark_sigs.benchmarking import read_dataset_for_evaluation, evaluate_dataset_outputs
from combine_predictions import METHODS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output-root', required=True, help='New directory for evaluation outputs')
    p.add_argument('--cohorts', nargs='+', default=['ALL','AML','COAD','IBC','OV'])
    a=p.parse_args(); summaries=[]
    for cohort in a.cohorts:
        ds=read_dataset_for_evaluation(cohort, a.data_root)
        if set(ds['methods']) != set(METHODS):
            raise ValueError(f'{cohort}: expected all eleven methods before evaluation')
        dest=Path(a.output_root)/cohort
        if dest.exists(): raise FileExistsError(f'Use a new output directory: {dest}')
        dest.mkdir(parents=True)
        overall, individual, _, _ = evaluate_dataset_outputs(
            dataset=cohort,out_dir=str(dest),truth=ds['truth'],all_genes=ds['all_genes'],
            methods=ds['methods'],truth_alts=ds['truth_alts'],bundle=ds['bundle'])
        if overall.empty: raise ValueError(f'{cohort}: no evaluation results')
        if set(overall['method']) != set(METHODS):
            raise ValueError(f'{cohort}: expected all eleven methods; found {list(overall["method"])}')
        summaries.append(overall)
    means=pd.concat(summaries, ignore_index=True)
    path=Path(a.output_root)/'equal_cohort_means.csv'
    means.groupby('method', sort=True)[['avg_f1','avg_precision','avg_recall','avg_jaccard']].mean().to_csv(path)
    print(f'Saved equal-cohort means: {path}')

if __name__ == '__main__': main()
