# Thesis repository update: replacements and remaining work

## Install the supplied files

This update was prepared against GitHub commit
`3628f40b380107a2ccc062d477775560d55d81ae`. It does not contain data, saved predictions
or a replacement simulation. Existing PPCA fitting/holdout code and simulation
algorithms are unchanged.

Unzip `Thesis_GitHub_Update.zip`. From any directory, check the target repository:

```bash
python /path/to/Thesis_GitHub_Update/install_update.py --repo /path/to/Expression-Signature-Discovery
```

If the check succeeds, apply the replacements:

```bash
python /path/to/Thesis_GitHub_Update/install_update.py --repo /path/to/Expression-Signature-Discovery --apply
```

The installer checks existing files against the reviewed GitHub versions, backs
up replaced files and copies only the files in the manifest. It stops before
writing if a target has local changes. If that happens, preserve your newer files
and compare them; do not force the update over them. Files already identical to
the supplied versions are skipped. The installer does not submit jobs, commit,
push, install dependencies, or modify your datasets or prediction files.

Alternatively, copy files manually from the archive's `files/` directory to the
same relative paths in the repository. The exact changed-file list and original
blob hashes are in `manifest.json`; prefer the guarded installer.

## What replaces what

All package paths below are relative to `source/benchmark_sigs/`.

| Replace the existing file | What changes |
|---|---|
| `benchmarking/__init__.py` | Remove undefined public exports. |
| `benchmarking/io.py` | Fix imports, forward filtering arguments, reject missing prediction files. |
| `benchmarking/snr.py` | Import co-occurrence helpers from their defining module. |
| `benchmarking/metrics.py` | Remove circular package imports. |
| `benchmarking/dataset_eval.py` | Remove circular/self-imports; reject absent predictions. |
| `methods/supervised/__init__.py` | Load optional DE/R modules lazily; fix public export list. |
| `methods/supervised/wrappers.py` | Separate adjusted caches; reject missing caches/entries. |
| `methods/supervised/deseq2.py` | Add optional status reporting to precomputation; keep fitting procedure. |
| `methods/supervised/limma.py` | Same status reporting addition. |
| `methods/supervised/edgeR.py` | Same status reporting addition. |
| `methods/supervised/normalise.py` | Correct comments/docstring; numerical transformation unchanged. |
| `methods/supervised/multivariate.py` | Label full-design functions as historical alternatives; fitting unchanged. |
| Repository `README.md` | Correct paths, eleven methods and workflow descriptions. |

Add the new `methods/supervised/result_status.py`, `scripts/thesis/`,
`requirements-thesis.txt`, this guide and `tests/test_thesis_repository_fixes.py`.
Also add `Demo/demo_simulation_all_cohorts.ipynb` and
`Demo/recorded_simulation_settings.json`. The notebook was recovered from your
saved files; cell outputs were cleared and its code was preserved. It records
all five cohorts, five alteration neighbours, seed 44, minimum subtype size six
and `clinical=None` for ALL. The existing AML-only notebook is preserved too.

**Do not replace multivariate.py with an old optimisation patch.** Final adjusted
analyses are routed through `scripts/thesis/reduced_multi/`. Its `run_chunk.R` and
`export_results.R` are byte-for-byte copies of the recovered final package.
prepare.py and collect.py retain the original scientific selection/packaging
logic, with additional provenance, output protection and status files. run_array.sh
has configurable paths instead of `/home/amcintosh` hard-coding.

## Run the checks first

From the repository root in your existing environment:

```bash
python -m pip install -e .
python tests/test_thesis_repository_fixes.py -v
python scripts/thesis/check_environment.py > environment_check.json
```

Eight focused tests passed here, including clean imports, cache separation,
filter-argument forwarding, fit statuses, strict combination, a small evaluation
and preservation of the original normalisation, plus a small Ridge runner and
reduced-model preparation check. Python compilation and shell
syntax checks also passed. R is unavailable here, so actual edgeR/limma fitting
must be checked in your existing cluster environment. The original full test suite
and all-cohort benchmark have not been rerun.

`requirements-thesis.txt` is a record of reported cluster Python versions, not an
instruction to replace a working environment immediately. R 4.5.3, edgeR 4.8.2 and
limma 3.66.0 were reported; the reduced runner also uses statmod and jsonlite.

## Existing completed analyses

Installing these files does not require rerunning completed jobs. First preserve
the final predictions, diagnostics, manifests and original scripts together. The
new runner below is for a new reproduction or an intentional new run. Do not mix
its results with existing files under the same output filenames.

The repository's old Demo/HPC_file.py depends on an absent legacy module and runs
a small subset. Use the new runner for a new run instead; the old demo is left
unchanged as historical material.

## Unadjusted DE, regression and Deconfounder: new runner

Example for one cohort/method, using your real paths:

```bash
python scripts/thesis/run_method.py \
  --alts data/ALL/alterations_ALL.csv \
  --rna data/ALL/rna_simulated_ALL.csv \
  --method edgeR --min-group-n 5 --cpus 3 \
  --outdir /path/to/NEW_runs/ALL/edgeR
```

Accepted labels: `DESeq2`, `limma`, `edgeR`, `Lasso`, `ElasticNet`, `Ridge`, `SVM`,
`RandomForest`, `Deconfounder`. This is a new entry point using the existing model
functions/settings; it is not claimed to be your original executed job script.
The Deconfounder implementation still needs the PPCA review described below.

Output includes signatures.joblib, a compatible supervised_sigs_METHOD.joblib,
status.json, settings.json, alteration filtering records and retained columns.
If a fit fails or is skipped, it writes diagnostics and refuses to package a
complete prediction file. A successful empty signature is stored explicitly.

For Slurm, activate your existing environment, create logs before submission and
export your actual paths. The 100-hour/8-GB request is a starting configuration,
not a validated runtime estimate for every cohort and method.

```bash
mkdir -p logs
export REPO_ROOT=/absolute/path/to/Expression-Signature-Discovery
export DATA_ROOT=/absolute/path/to/data
export RUN_ROOT=/absolute/path/to/NEW_runs
export DATASET=ALL
export METHOD=edgeR
sbatch --export=ALL scripts/thesis/run_method.slurm
```

## Adjusted edgeR and limma: recovered final reduced workflow

Both adjusted methods are produced together. Preparation is done once per cohort:

```bash
python scripts/thesis/reduced_multi/prepare.py \
  --dataset ALL --input-dir /absolute/path/to/data/ALL \
  --work-root /absolute/path/to/NEW_reduced_runs \
  --max-covariates 5 --min-group-n 5
```

The manifest fixes the target-specific covariates for both methods. Do not run
prepare.py again over existing checkpoints; resume the existing manifest or use
a new work-root. Inspect settings.json and the retained-ID list.

For a small R check on the first target, use the same environment as the cluster:

```bash
Rscript --vanilla scripts/thesis/reduced_multi/run_chunk.R \
  /absolute/path/to/NEW_reduced_runs/ALL 0 1
```

The script logs failures in FAIL_target_*.txt. Check that the first target has
both an edgeR and a limma result before submitting the full array. Repeating a
completed target is supported by checkpointing.

Set the array size from the manifest, not from hard-coded historical counts:

```bash
mkdir -p logs
export REPO_ROOT=/absolute/path/to/Expression-Signature-Discovery
export WORK_ROOT=/absolute/path/to/NEW_reduced_runs
export DATASET=ALL
export CHUNK_SIZE=5
LAST=$(python -c 'import json,os,math; from pathlib import Path; n=len(json.loads((Path(os.environ["WORK_ROOT"])/os.environ["DATASET"]/"manifest.json").read_text())); print(math.ceil(n/int(os.environ["CHUNK_SIZE"]))-1)')
sbatch --array="0-${LAST}" --export=ALL scripts/thesis/reduced_multi/run_array.sh
```

After all chunks finish:

```bash
Rscript --vanilla scripts/thesis/reduced_multi/export_results.R /absolute/path/to/NEW_reduced_runs/ALL
python scripts/thesis/reduced_multi/collect.py --dataset ALL --work-root /absolute/path/to/NEW_reduced_runs
```

The collector refuses missing targets and writes edgeRMulti_sigs.joblib,
LimmaMulti_sigs.joblib, compatible supervised files, and separate status files.
Repeat for AML, COAD, IBC and OV using the same options and their own input folders.

## Combining predictions

Create an inputs JSON mapping the eleven labels to file/status paths. For example:

```json
{
  "DESeq2": {"file": "/runs/ALL/DESeq2/signatures.joblib", "status": "/runs/ALL/DESeq2/status.json"},
  "limma": {"file": "/runs/ALL/limma/signatures.joblib", "status": "/runs/ALL/limma/status.json"},
  "LimmaMulti": {"file": "/reduced/ALL/LimmaMulti_sigs.joblib", "status": "/reduced/ALL/LimmaMulti_status.json"},
  "edgeR": {"file": "/runs/ALL/edgeR/signatures.joblib", "status": "/runs/ALL/edgeR/status.json"},
  "edgeRMulti": {"file": "/reduced/ALL/edgeRMulti_sigs.joblib", "status": "/reduced/ALL/edgeRMulti_status.json"},
  "Deconfounder": {"file": "/runs/ALL/Deconfounder/signatures.joblib", "status": "/runs/ALL/Deconfounder/status.json"},
  "Lasso": {"file": "/runs/ALL/Lasso/signatures.joblib", "status": "/runs/ALL/Lasso/status.json"},
  "Ridge": {"file": "/runs/ALL/Ridge/signatures.joblib", "status": "/runs/ALL/Ridge/status.json"},
  "ElasticNet": {"file": "/runs/ALL/ElasticNet/signatures.joblib", "status": "/runs/ALL/ElasticNet/status.json"},
  "SVM": {"file": "/runs/ALL/SVM/signatures.joblib", "status": "/runs/ALL/SVM/status.json"},
  "RandomForest": {"file": "/runs/ALL/RandomForest/signatures.joblib", "status": "/runs/ALL/RandomForest/status.json"}
}
```

All files must refer to the same aligned inputs and retained alteration set.

```bash
python scripts/thesis/combine_predictions.py \
  --inputs /path/to/ALL_inputs.json \
  --expected-alts /reduced/ALL/alterations_clean.csv \
  --rna /data/ALL/rna_simulated_ALL.csv \
  --output /new_evaluation_inputs/ALL/combined_signatures_ALL.joblib
```

The combiner accepts plain alteration→genes files and compatible nested files.
It requires all eleven labels, expected targets and successful statuses, validates
gene identifiers, and refuses an existing output filename. The output is
alteration→method→genes. Retained predictors without truth are allowed here;
evaluation restricts to truth-bearing alterations.

Historical files may lack status.json. After reviewing their original logs and
diagnostics, omit the unavailable status entries and use
`--allow-unverified-existing`. The provenance explicitly records unverified
status. This does not certify that historical empty results were successful.

## Evaluation outputs

The data-root needs a directory for each cohort containing matching alterations,
simulated RNA, truth JSON and combined predictions. Use a new output-root:

```bash
python scripts/thesis/evaluate.py \
  --data-root /new_evaluation_inputs \
  --output-root /new_evaluation_outputs
```

This computes the standard per-alteration/per-cohort metrics and equally weighted
cohort means. It does not replace the original figure/table production scripts.

## Thesis wording

The Google Drive master's Section 2.7 has been updated to describe the reduced
adjusted models. The same replacement paragraph is supplied separately as
`Chapter_2_Section_2_7_Replacement.txt` for any independently maintained chapter
copy. Other scientific descriptions, the AI statement and results were preserved.

## What still needs your files or cluster access

1. **Executed PPCA version:** provide the ppca.py/pipeline.py actually used for the
   final Deconfounder run, or its code snapshot/commit and logs. The current holdout
   bug is reproducible, but fixing it changes modelling behaviour. It is not patched
   silently in this update. Any confirmed correction needs a separate version and
   a decision about rerunning that method.
2. **Exact final figures/tables:** provide the final plotting/table scripts you ran.
   Styling helpers and older candidates exist, but their identity as the final
   production pipeline is not established. I have not invented replacement figures.
3. **Original inputs and simulation provenance:** the recovered five-cohort
   notebook and extracted settings are included. To prove an exact reproduction,
   retain its matching input files, cohort-specific DESeq2 summaries and saved
   scaling/alignment records. File paths in the notebook need adapting to your
   computer. Simulation algorithms and clinical header handling are unchanged;
   a clean run against the original inputs is still required before describing
   the notebook as a fully verified reproduction.
4. **Cluster validation:** run the environment check and first reduced target in
   your actual myenv. This environment has no R, so numerical equivalence of the
   R fits could not be tested here. Cluster partition, memory/time requests and
   absolute paths must match your account.
5. **Historical provenance:** retain the final combined predictions with their
   logs/settings and original script snapshots. The recovered package and recorded
   completion counts support the final reduced workflow, but this update has not
   matched all deposited predictions to script/input hashes.

Nothing in this package submits a new job automatically. No GitHub commit or push
was made; review/install the supplied replacements in your own checkout first.
