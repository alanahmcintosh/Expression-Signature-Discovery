#!/usr/bin/env python3
"""Record actual environment versions without installing or changing packages."""
import importlib.metadata, json, platform, shutil, subprocess
report={'python':platform.python_version(),'python_packages':{}}
for name in ['numpy','pandas','scipy','scikit-learn','joblib','pydeseq2','rpy2','matplotlib']:
    try:report['python_packages'][name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:report['python_packages'][name]='NOT INSTALLED'
if shutil.which('Rscript'):
    r=subprocess.run(['Rscript','--vanilla','-e',
       'print(R.version.string); for(p in c("edgeR","limma","statmod","jsonlite")) { cat(p,": "); if(requireNamespace(p,quietly=TRUE)) print(packageVersion(p)) else cat("NOT INSTALLED\\n") }; sessionInfo()'],capture_output=True,text=True)
    report['R']=r.stdout;report['R_stderr']=r.stderr;report['R_exit_code']=r.returncode
else:report['R']='Rscript NOT FOUND'
print(json.dumps(report,indent=2))
