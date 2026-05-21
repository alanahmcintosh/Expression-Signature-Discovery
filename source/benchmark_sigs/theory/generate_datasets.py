from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_sigs.simulate.rna.nb_sampling import sample_nb
from benchmark_sigs.theory.dataset_utils import DATASET_DIR, generate_conditions


def make_design(n_per_group, p, q, rng):
    x = np.array([0] * n_per_group + [1] * n_per_group)

    z = np.zeros(len(x), dtype=int)
    z[x == 1] = rng.binomial(1, p, size=(x == 1).sum())
    z[x == 0] = rng.binomial(1, q, size=(x == 0).sum())

    return pd.DataFrame({"x": x, "z": z})


def design_is_valid(design):
    if design["z"].nunique() < 2:
        return False

    mat = np.column_stack(
        [
            np.ones(len(design)),
            design[["x", "z"]].to_numpy(dtype=float),
        ]
    )

    return np.linalg.matrix_rank(mat) == mat.shape[1]


def simulate_counts(
    design,
    log_fc_x,
    dispersion,
    n_genes,
    mu_x0,
    seed,
):
    rng = np.random.default_rng(seed)
    n_samples = design.shape[0]

    gene_means = rng.gamma(shape=2.0, scale=mu_x0 / 2.0, size=n_genes)
    gene_means = np.maximum(gene_means, 1.0)

    mu = np.tile(gene_means, (n_samples, 1))

    # gene_1 is the only truly x-driven gene
    mu[:, 0] = np.where(
        design["x"].to_numpy() == 1,
        mu_x0 * np.exp(log_fc_x),
        mu_x0,
    )

    dispersions = np.full(n_genes, dispersion)

    counts = sample_nb(
        mu=mu,
        dispersions=dispersions,
        rng=rng,
    )

    return pd.DataFrame(
        counts,
        columns=[f"gene_{i + 1}" for i in range(n_genes)],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-reps", type=int, default=25)
    parser.add_argument("--n-genes", type=int, default=250)
    parser.add_argument("--mu-x0", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.overwrite and DATASET_DIR.exists():
        for d in DATASET_DIR.glob("dataset_*"):
            for f in d.glob("*"):
                f.unlink()
            d.rmdir()

    DATASET_DIR.mkdir(exist_ok=True)

    conditions = generate_conditions(seed=args.seed)
    dataset_idx = 0

    for cond_idx, condition in enumerate(conditions):
        for rep in range(args.n_reps):
            seed = (cond_idx * 100_000) + rep

            rng = np.random.default_rng(seed)

            design = make_design(
                n_per_group=condition["n_per_group"],
                p=condition["p"],
                q=condition["q"],
                rng=rng,
            )

            # Avoid wasted method fitting later
            if not design_is_valid(design):
                continue

            counts = simulate_counts(
                design=design,
                log_fc_x=condition["log_fc_x"],
                dispersion=condition["dispersion"],
                n_genes=args.n_genes,
                mu_x0=args.mu_x0,
                seed=seed + 50_000,
            )

            dataset_dir = DATASET_DIR / f"dataset_{dataset_idx:06d}"
            dataset_dir.mkdir(exist_ok=True)

            counts.to_parquet(dataset_dir / "counts.parquet", index=False)
            design.to_csv(dataset_dir / "metadata.csv", index=False)

            record = {
                **condition,
                "replicate": rep,
                "condition_index": cond_idx,
                "dataset_id": dataset_dir.name,
                "n_genes": args.n_genes,
                "mu_x0": args.mu_x0,
            }

            with open(dataset_dir / "condition.json", "w") as f:
                json.dump(record, f, indent=2)

            dataset_idx += 1

    print(f"Generated {dataset_idx} datasets in {DATASET_DIR}")


if __name__ == "__main__":
    main()


