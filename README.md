# Expression Signature Discovery

A framework for simulating cancer expression data and benchmarking methods that identify gene expression signatures associated with genomic alterations.

The framework uses observed alteration and expression profiles from five cancer cohorts: acute lymphoblastic leukaemia (ALL), acute myeloid leukaemia (AML), colorectal adenocarcinoma (COAD), invasive breast carcinoma (IBC) and ovarian serous carcinoma (OV). Known alteration-specific target sets and expression effects provide a reference for evaluating signature recovery.

## Repository structure

| Directory | Contents |
|---|---|
| `source/benchmark_sigs/preprocess/` | Input processing, feature filtering and sample alignment |
| `source/benchmark_sigs/simulate/` | Alteration simulation, expression backgrounds, signature generation and effect injection |
| `source/benchmark_sigs/methods/supervised/` | Statistical and machine learning methods |
| `source/benchmark_sigs/benchmarking/` | Signature processing, recovery metrics and evaluation |
| `scripts/thesis/` | Method execution, prediction combination and evaluation |
| `scripts/thesis/reduced_multi/` | Target-specific adjusted edgeR and limma analyses |
| `Demo/` | Simulation notebooks and recorded cohort settings |
| `data/` | Cohort-specific alteration, expression, truth and prediction files |
| `tests/` | Tests for package functionality and workflow checks |

## Installation

From the repository root:

```bash
python -m pip install -e .
```

The differential expression workflows require R and the R packages `edgeR`, `limma` and `statmod`. The reduced-model workflow also requires `jsonlite`.

Python package versions reported for the cluster analyses are listed in `requirements-thesis.txt`. Record the current environment using:

```bash
python scripts/thesis/check_environment.py > environment.json
```

## Signature discovery methods

Eleven methods are evaluated:

| Method | Output label |
|---|---|
| DESeq2, implemented through PyDESeq2 | `DESeq2` |
| limma-voom | `limma` |
| Adjusted limma-voom | `LimmaMulti` |
| edgeR | `edgeR` |
| Adjusted edgeR | `edgeRMulti` |
| Lasso | `Lasso` |
| Elastic Net | `ElasticNet` |
| Ridge regression | `Ridge` |
| Linear support vector regression | `SVM` |
| Random Forest regression | `RandomForest` |
| PPCA-based latent-factor adjustment with Lasso | `Deconfounder` |

Regression models use alteration indicators as predictors and individual genes' expression as outcomes. Predicted signatures contain genes for which the focal alteration is selected according to the method-specific coefficient or stability rule.

Adjusted edgeR and limma use separate models for each focal alteration. Up to five additional alteration covariates are selected by absolute Pearson correlation between binary indicators, with sequential full-rank checks. Both methods use the same target-specific design, TMM normalisation and design-aware gene filtering. The full-design functions in `multivariate.py` provide alternative implementations.

## Simulation

Alteration profiles are generated through subtype-aware neighbourhood sampling. Expression backgrounds are constructed by mixing neighbouring observed expression profiles. Target genes and signed log2 effects are assigned to eligible alterations, and their accumulated effects modify the background means multiplicatively.

The analysis settings include:

- Random seed: 44.
- Alteration neighbourhood: five neighbours.
- Expression-background neighbourhood: three neighbours.
- Signature size: 10–300 targets, limited by the available gene universe.
- Global upper bound on assigned absolute log2 effects: 12.

Signature genes undergo negative-binomial sampling; other genes are rounded to integer values. Source expression measurements converted to pseudo-counts retain their origin as processed abundance estimates. Saved truth signatures identify injected targets; backgrounds may retain expression associations inherited from observed data.

The five-cohort workflow is illustrated in `Demo/demo_simulation_all_cohorts.ipynb`, with recorded options in `Demo/recorded_simulation_settings.json`. Input paths must be adapted to the local data location. Some analysis settings are specified by the calling notebook rather than by function defaults.

## Input files

Each cohort directory contains:

| File | Description |
|---|---|
| `alterations_COHORT.csv` | Simulated alteration matrix |
| `alt_real_COHORT.csv` | Observed alteration matrix |
| `rna_simulated_COHORT.csv` | Simulated expression matrix |
| `rna_real_COHORT.csv` | Source expression on the preprocessing scale |
| `true_signatures_COHORT.json` | Assigned target genes and expression effects |
| `combined_signatures_COHORT.joblib` | Combined predicted signatures |

Alteration and expression matrices have samples in rows and features or genes in columns. Matching sample identifiers are required.

## Running methods

For example, run unadjusted edgeR on ALL:

```bash
python scripts/thesis/run_method.py \
  --alts data/ALL/alterations_ALL.csv \
  --rna data/ALL/rna_simulated_ALL.csv \
  --method edgeR \
  --min-group-n 5 \
  --cpus 3 \
  --outdir results/ALL/edgeR
```

This entry point supports the nine methods without the adjusted labels. It writes predictions, filtering records, settings and per-alteration status. Use a new output directory for each run.

Adjusted edgeR and limma use `scripts/thesis/reduced_multi/`:

1. `prepare.py` aligns inputs, filters alteration predictors and creates the target-specific covariate manifest.
2. `run_chunk.R` fits both methods for the specified chunk and saves per-target checkpoints. `run_array.sh` supports Slurm array execution.
3. `export_results.R` exports signatures and diagnostics.
4. `collect.py` checks completeness and packages the adjusted predictions.

Run all chunks defined by the manifest before collecting results. The Slurm scripts require the analysis environment to be activated and the repository, input and output paths to be supplied through their documented environment variables.

## Combining and evaluating predictions

`scripts/thesis/combine_predictions.py` combines an explicit set of eleven method files. It checks expected alteration identifiers, gene identifiers and result statuses. Historical files without status records require the explicit `--allow-unverified-existing` option; their provenance records that status was not verified.

Evaluate prepared cohort directories with:

```bash
python scripts/thesis/evaluate.py \
  --data-root evaluation_inputs \
  --output-root evaluation_outputs
```

Recovery metrics include precision, recall, F1 and Jaccard similarity, with accuracy and Matthews correlation coefficient also calculated. Scores are averaged across retained truth-bearing alterations within each cohort. Overall summaries give equal weight to each cohort. Missing predictions raise an error; successfully empty signatures must be stored explicitly.

Command-line options are available through:

```bash
python scripts/thesis/run_method.py --help
python scripts/thesis/reduced_multi/prepare.py --help
python scripts/thesis/reduced_multi/collect.py --help
python scripts/thesis/combine_predictions.py --help
python scripts/thesis/evaluate.py --help
```

## Validation and implementation notes

Run the focused workflow checks with:

```bash
python tests/test_thesis_repository_fixes.py -v
```

These checks cover imports, prediction handling, filtering arguments, normalisation and small Python workflow examples. Numerical validation of R-based analyses requires the corresponding R environment.

Regression expression preprocessing applies ratio-like normalisation, followed by `ln(normalised expression + 2)` and gene-wise standardisation. The PPCA holdout procedure requires validation against the implementation used for the reported results.

## License

See [LICENSE](LICENSE).
