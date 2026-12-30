"""Small functional checks; no R or full benchmarking run required."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
import unittest
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
sys.path.insert(0,str(ROOT/'scripts/thesis'))

class RepositoryFixes(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp_path=Path(self.temp.name)
    def setattr(self,obj,name,value):
        p=patch.object(obj,name,value);p.start();self.addCleanup(p.stop)

    def test_clean_imports_without_optional_r(self):
        tmp_path=self.tmp_path
        monkeypatch=self
        subprocess.run([sys.executable,'-c','import benchmark_sigs.benchmarking; from benchmark_sigs.methods.supervised import fit_alt_to_expr_weights_ridge'],
                       env={**__import__('os').environ,'PYTHONPATH':str(ROOT/'source')},check=True)

    def test_status_distinguishes_empty_failed_and_skipped(self):
        tmp_path=self.tmp_path
        monkeypatch=self
        from benchmark_sigs.methods.supervised.result_status import precompute_binary_with_status
        X=pd.DataFrame({'empty':[0,0,1,1], 'bad':[0,0,1,1], 'small':[0,0,0,1]})
        Y=pd.DataFrame({'gene':[5,6,7,8]})
        def fit_one(**kw):
            if kw['alt_name']=='bad': raise RuntimeError('deliberate fitting failure')
            return pd.DataFrame({'padj':[1.]},index=['gene']), []
        _,s,status=precompute_binary_with_status(X,Y,fit_one,min_group_n=2,return_status=True)
        assert s['empty']==[] and s['bad']==[]
        assert status['empty']['status']=='success_empty'
        assert status['bad']['status']=='failed'
        assert status['small']['status']=='skipped_group_size'

    def test_adjusted_caches_and_missing_predictions(self):
        tmp_path=self.tmp_path
        monkeypatch=self
        from benchmark_sigs.methods.supervised.wrappers import create_supervised_signatures
        X=pd.DataFrame({'alt':[0]*5+[1]*5});Y=pd.DataFrame({'g':range(10)})
        with self.assertRaises(ValueError): create_supervised_signatures(X,Y,'alt',method='all')
        assert create_supervised_signatures(X,Y,'alt',method='LimmaMulti',limma_sigs={'alt':['old']},limma_multi_sigs={'alt':['adjusted']})['LimmaMulti']==['adjusted']
        with self.assertRaises(KeyError): create_supervised_signatures(X,Y,'alt',method='edgeR',edger_sigs={})

    def test_filter_parameters_forwarded(self):
        tmp_path=self.tmp_path
        monkeypatch=self
        import benchmark_sigs.benchmarking.io as io
        monkeypatch.setattr(io,'load_truth_rich',lambda *a:{})
        monkeypatch.setattr(io,'load_rna_gene_universe',lambda *a:(set(),None))
        monkeypatch.setattr(io,'load_alterations',lambda *a:pd.DataFrame())
        def inspect(*args,**kw):
            assert kw['min_group_n']==9 and kw['min_residual_df']==12
            raise RuntimeError('verified forwarding')
        monkeypatch.setattr(io,'sanitize_binary_design',inspect)
        with self.assertRaisesRegex(RuntimeError, 'verified forwarding'):
            io.load_dataset_bundle('ALL',tmp_path,min_group_n=9,min_residual_df=12)

    def test_combiner_validates_all_methods_and_status(self):
        tmp_path=self.tmp_path
        monkeypatch=self
        from combine_predictions import combine, METHODS
        inputs={}
        for method in METHODS:
            f=tmp_path/f'{method}.joblib';joblib.dump({'a':[]},f)
            status=tmp_path/f'{method}.json';status.write_text(json.dumps({'a':{'status':'success_empty'}}))
            inputs[method]={'file':str(f),'status':str(status)}
        result,_=combine(inputs,['a']);assert len(result['a'])==11
        Path(inputs['edgeR']['status']).write_text(json.dumps({'a':{'status':'failed'}}))
        with self.assertRaisesRegex(ValueError, 'failed status'): combine(inputs,['a'])

    def test_end_to_end_evaluation(self):
        tmp_path=self.tmp_path
        monkeypatch=self
        from benchmark_sigs.benchmarking import evaluate_dataset
        d=tmp_path/'ALL';d.mkdir()
        X=pd.DataFrame({'a':[0]*10+[1]*10,'b':[0,1]*10},index=[f's{i}' for i in range(20)])
        X.to_csv(d/'alterations_ALL.csv')
        pd.DataFrame({'g1':np.arange(20)+1,'g2':np.arange(20)+2,'g3':np.arange(20)+3},index=X.index).to_csv(d/'rna_simulated_ALL.csv')
        truth={'a':{'targets':['g1'],'effects':{'g1':1}},'b':{'targets':['g2'],'effects':{'g2':-1}}}
        (d/'true_signatures_ALL.json').write_text(json.dumps(truth))
        joblib.dump({'a':{'method':['g1']},'b':{'method':[]}},d/'combined_signatures_ALL.joblib')
        overall,individual,_,_=evaluate_dataset('ALL',str(tmp_path))
        assert overall.iloc[0]['avg_f1']==0.5
        assert len(individual)==2
        joblib.dump({'a':{'method':['g1']}},d/'combined_signatures_ALL.joblib')
        with self.assertRaisesRegex(ValueError, 'Missing prediction'): evaluate_dataset('ALL',str(tmp_path))

    def test_normalisation_preserves_original_transformation(self):
        tmp_path=self.tmp_path
        monkeypatch=self
        from benchmark_sigs.methods.supervised.normalise import normalize_counts_log_cpm
        Y=pd.DataFrame({'g1':[1.,2.],'g2':[2.,4.]})
        factors=np.array([1/np.sqrt(2),np.sqrt(2)])
        expected=np.log1p(Y.div(factors,axis=0)+1)
        np.testing.assert_allclose(normalize_counts_log_cpm(Y,zscore=False),expected)

    def test_new_runner_and_reduced_preparation(self):
        root=self.tmp_path
        X=pd.DataFrame({'a':[0]*10+[1]*10,'b':[0,1]*10})
        Y=pd.DataFrame(np.random.default_rng(44).integers(1,30,(20,4)),columns=['g1','g2','g3','g4'])
        X.to_csv(root/'alterations_ALL.csv');Y.to_csv(root/'rna_simulated_ALL.csv')
        env={**__import__('os').environ,'PYTHONPATH':str(ROOT/'source'),'OPENBLAS_NUM_THREADS':'1'}
        subprocess.run([sys.executable,str(ROOT/'scripts/thesis/run_method.py'),
            '--alts',str(root/'alterations_ALL.csv'),'--rna',str(root/'rna_simulated_ALL.csv'),
            '--method','Ridge','--outdir',str(root/'run'),'--cpus','1'],check=True,env=env)
        status=json.loads((root/'run/status.json').read_text())
        assert set(status)=={'a','b'} and all(v['status'].startswith('success') for v in status.values())
        subprocess.run([sys.executable,str(ROOT/'scripts/thesis/reduced_multi/prepare.py'),
            '--dataset','ALL','--input-dir',str(root),'--work-root',str(root/'reduced')],check=True,env=env)
        manifest=json.loads((root/'reduced/ALL/manifest.json').read_text())
        assert len(manifest)==2 and manifest[0]['covariates']==['b']

if __name__ == "__main__": unittest.main()
