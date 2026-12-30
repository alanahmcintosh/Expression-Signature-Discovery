#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import joblib
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--work-root',default=str(Path.home()/'reduced_multi_results'));a=p.parse_args()
root=Path(a.work_root).expanduser()/a.dataset
manifest=json.loads((root/'manifest.json').read_text())
expected={v['target'] for v in manifest}
for method in ['edgeR','limma']:
    sig_path=root/f'{method}_signatures.json'
    if not sig_path.exists():raise SystemExit('First run Rscript export_results.R '+str(root))
    signatures=json.loads(sig_path.read_text())
    # jsonlite may encode a single-gene signature as a scalar.
    signatures={k: ([] if v is None else ([v] if isinstance(v,str) else list(v))) for k,v in signatures.items()}
    missing=expected-set(signatures)
    if missing:
        raise SystemExit(f'{method}: missing {len(missing)} results; NOT packaging incomplete joblib. First missing: {sorted(missing)[:10]}')
    # Matches create_supervised_signatures output structure.
    method_label='edgeRMulti' if method=='edgeR' else 'LimmaMulti'
    bundled={target:{method_label:signatures[target]} for target in signatures}
    joblib.dump(signatures,root/f'{method_label}_sigs.joblib',compress=3)
    joblib.dump(bundled,root/f'supervised_sigs_{method_label}.joblib',compress=3)
    diagnostics=json.loads((root/f'{method}_diagnostics.json').read_text())
    statuses={target: {'status': 'success' if signatures[target] else 'success_empty',
                       'n_selected': len(signatures[target]),
                       'n_tested': diagnostics[target]['n_genes']}
              for target in expected}
    (root/f'{method_label}_status.json').write_text(json.dumps(statuses,indent=2))
    print(f'[PACKAGED] {a.dataset} {method_label} {len(signatures)} targets')
print('[DONE] Complete packages in',root)
