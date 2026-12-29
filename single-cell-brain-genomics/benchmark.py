"""Donor-disjoint cell-label transfer across two brain regions."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler

SEED = 0
N_FOLDS = 5
N_FEATURES = 2000
N_PCS = 50
TARGET_SUM = 1e4
OBS_COLUMNS = ("donor", "region", "label")
MODELS = ("nearest_centroid", "logistic_regression")
MAPMYCELLS = "mapmycells_whb"
CROSSWALK_LEVELS = ("cluster", "supercluster")
CROSSWALK_MIN_N = 5
SCHEMA_VERSION = "1.1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_str_array(values) -> np.ndarray:
    series = pd.Series(values, copy=False).astype("string")
    if series.isna().any() or series.str.strip().eq("").any():
        raise ValueError("Missing values are not allowed in donor, region, label, or IDs.")
    return series.astype(str).to_numpy()


def _matrix_values(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.data
    return np.asarray(matrix).ravel()


def _assert_raw_counts(matrix) -> None:
    if not sparse.issparse(matrix):
        raise ValueError("Count matrix must be sparse raw counts.")
    values = _matrix_values(matrix)
    if values.size == 0:
        return
    if not np.isfinite(values).all():
        raise ValueError("Count matrix contains non-finite values.")
    if np.min(values) < 0:
        raise ValueError("Count matrix contains negative values.")
    if not np.equal(values, np.round(values)).all():
        raise ValueError("Count matrix must contain integer raw counts.")


def load_dataset(path: Path) -> ad.AnnData:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"H5AD not found: {path}")
    adata = ad.read_h5ad(path)
    missing = [column for column in OBS_COLUMNS if column not in adata.obs]
    if missing:
        raise ValueError(f"obs is missing required columns: {missing}")

    adata.obs_names = pd.Index(_as_str_array(adata.obs_names), name=adata.obs_names.name)
    adata.var_names = pd.Index(_as_str_array(adata.var_names), name=adata.var_names.name)
    if not adata.obs_names.is_unique:
        raise ValueError("Cell IDs in obs_names must be unique.")
    if not adata.var_names.is_unique:
        raise ValueError("Gene IDs in var_names must be unique.")
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("AnnData must contain cells and genes.")

    for column in OBS_COLUMNS:
        adata.obs[column] = _as_str_array(adata.obs[column])

    regions = sorted(adata.obs["region"].unique())
    if len(regions) != 2:
        raise ValueError(f"Expected exactly two regions, found {regions}.")

    _assert_raw_counts(adata.X)
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("Every cell must have a positive raw-count total.")
    gene_order = np.argsort(adata.var_names.to_numpy(), kind="mergesort")
    cell_order = np.argsort(adata.obs_names.to_numpy(), kind="mergesort")
    adata = adata[cell_order, gene_order].copy()
    adata.X = sparse.csr_matrix(adata.X)
    adata.X.sort_indices()
    return adata


def assign_donor_folds(donors, n_folds: int = N_FOLDS) -> dict[str, int]:
    unique = sorted({str(donor) for donor in donors})
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    if len(unique) < n_folds:
        raise ValueError(
            f"Need at least {n_folds} donors for {n_folds}-fold CV, found {len(unique)}."
        )
    return {donor: index % n_folds for index, donor in enumerate(unique)}


def _sparse_variance(matrix) -> np.ndarray:
    matrix = sparse.csr_matrix(matrix, dtype=np.float64)
    mean = np.asarray(matrix.mean(axis=0)).ravel()
    mean_sq = np.asarray(matrix.multiply(matrix).mean(axis=0)).ravel()
    variance = np.maximum(mean_sq - mean**2, 0.0)
    return variance


def select_train_genes(train: ad.AnnData, n_features: int) -> np.ndarray:
    if n_features < 1:
        raise ValueError("n_features must be positive.")
    variance = _sparse_variance(train.X)
    names = train.var_names.to_numpy()
    order = np.lexsort((names, -variance))
    keep = min(n_features, train.n_vars)
    selected = np.sort(order[:keep])
    if selected.size == 0:
        raise ValueError("Feature selection retained no genes.")
    return selected


def _normalize_log1p(adata: ad.AnnData) -> ad.AnnData:
    out = adata.copy()
    sc.pp.normalize_total(out, target_sum=TARGET_SUM)
    sc.pp.log1p(out)
    if sparse.issparse(out.X):
        out.X = sparse.csr_matrix(out.X)
    return out


def preprocess_train_test(
    train: ad.AnnData,
    test: ad.AnnData,
    n_features: int = N_FEATURES,
    n_pcs: int = N_PCS,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, dict]:
    train_norm = _normalize_log1p(train)
    test_norm = _normalize_log1p(test)
    selected = select_train_genes(train_norm, n_features)
    genes = train_norm.var_names.to_numpy()[selected]

    train_x = train_norm[:, selected].X
    test_x = test_norm[:, selected].X
    if sparse.issparse(train_x):
        train_x = train_x.toarray()
    if sparse.issparse(test_x):
        test_x = test_x.toarray()
    train_x = np.asarray(train_x, dtype=np.float64)
    test_x = np.asarray(test_x, dtype=np.float64)

    scaler = StandardScaler(with_mean=True, with_std=True)
    train_scaled = scaler.fit_transform(train_x)
    test_scaled = scaler.transform(test_x)

    n_components = min(n_pcs, train_scaled.shape[0] - 1, train_scaled.shape[1])
    if n_components < 1:
        raise ValueError("Not enough training cells or genes for PCA.")
    pca = PCA(n_components=n_components, svd_solver="full")
    train_pcs = pca.fit_transform(train_scaled)
    test_pcs = pca.transform(test_scaled)
    if not np.isfinite(train_pcs).all() or not np.isfinite(test_pcs).all():
        raise ValueError("PCA produced non-finite values.")
    audit = {
        "n_genes_selected": int(len(genes)),
        "genes": genes.tolist(),
        "n_pcs": int(n_components),
        "scaler_fit_on": "train",
        "pca_fit_on": "train",
        "feature_selection_fit_on": "train",
    }
    return train_pcs, test_pcs, audit


def make_model(name: str, seed: int = SEED):
    if name == "nearest_centroid":
        return NearestCentroid(metric="euclidean")
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def _safe_macro(y_true, y_pred) -> dict[str, float]:
    labels = np.unique(y_true)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def classification_report(y_true, y_pred, labels: list[str]) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    per_class = []
    for index, label in enumerate(labels):
        per_class.append(
            {
                "label": label,
                "support": int(support[index]),
                "predicted_support": int(matrix[:, index].sum()),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "n_errors": int(support[index] - matrix[index, index]),
            }
        )
    metrics = _safe_macro(y_true, y_pred)
    metrics.update(
        {
            "n_test": int(len(y_true)),
            "n_errors": int(np.sum(y_true != y_pred)),
            "labels": labels,
            "confusion_matrix": matrix.astype(int).tolist(),
            "per_class": per_class,
        }
    )
    return metrics


def _split_indices(adata: ad.AnnData, source: str, target: str, held_out: set[str]):
    donors = adata.obs["donor"].to_numpy()
    regions = adata.obs["region"].to_numpy()
    train_mask = (regions == source) & ~np.isin(donors, list(held_out))
    test_mask = (regions == target) & np.isin(donors, list(held_out))
    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    return train_idx, test_idx


def assert_no_leakage(
    adata: ad.AnnData,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    source: str,
    target: str,
    held_out: set[str],
) -> None:
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError("Each fold needs non-empty train and test partitions.")
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError("Train and test cell indices overlap.")

    train = adata[train_idx]
    test = adata[test_idx]
    train_donors = set(train.obs["donor"])
    test_donors = set(test.obs["donor"])
    if train_donors & held_out:
        raise ValueError("Training donors overlap the held-out fold.")
    if train_donors & test_donors:
        raise ValueError("Donor leakage between train and test.")
    if not test_donors <= held_out:
        raise ValueError("Test donors must belong to the held-out fold.")
    if set(train.obs["region"]) != {source}:
        raise ValueError("Training cells must come only from the source region.")
    if set(test.obs["region"]) != {target}:
        raise ValueError("Test cells must come only from the target region.")
    if set(train.obs_names) & set(test.obs_names):
        raise ValueError("Train and test cell IDs overlap.")


def _unsupported_classes(train_labels, test_labels) -> list[str]:
    train_set = set(map(str, train_labels))
    test_set = set(map(str, test_labels))
    return sorted(test_set - train_set)


def load_assignments(path: Path, cell_ids: pd.Index) -> pd.DataFrame:
    assignments = pd.read_csv(path, dtype=str, keep_default_na=False)
    node_ids = [f"{level}_label" for level in CROSSWALK_LEVELS]
    node_columns = node_ids if set(node_ids) <= set(assignments) else list(CROSSWALK_LEVELS)
    fields = ["cell_id", *node_columns]
    if not set(fields) <= set(assignments):
        raise ValueError(f"MapMyCells assignments must include {fields}.")
    assignments = assignments[fields].set_index("cell_id", verify_integrity=True)
    assignments.columns = list(CROSSWALK_LEVELS)
    if set(assignments.index) != set(cell_ids) or (assignments == "").any().any():
        raise ValueError("Nonempty MapMyCells assignments must cover exactly the benchmark cell IDs.")
    # Source labels alone define the crosswalk. Pair source and target by cell ID.
    return assignments.loc[cell_ids]


def translate_assignments(train: pd.DataFrame, train_labels, test: pd.DataFrame):
    labeled = train.assign(atlas_label=train_labels)
    lookups = {}
    for level in CROSSWALK_LEVELS:
        lookup = {}
        for node, group in labeled.groupby(level, sort=True):
            if len(group) >= CROSSWALK_MIN_N:
                counts = Counter(group["atlas_label"])
                lookup[node] = min(counts, key=lambda label: (-counts[label], label))
        lookups[level] = lookup
    counts = Counter(train_labels)
    majority = min(counts, key=lambda label: (-counts[label], label))
    resolution = Counter({level: 0 for level in (*CROSSWALK_LEVELS, "majority")})
    predictions = []
    for cluster, supercluster in test[list(CROSSWALK_LEVELS)].itertuples(index=False, name=None):
        if cluster in lookups["cluster"]:
            predictions.append(lookups["cluster"][cluster])
            resolution["cluster"] += 1
        elif supercluster in lookups["supercluster"]:
            predictions.append(lookups["supercluster"][supercluster])
            resolution["supercluster"] += 1
        else:
            predictions.append(majority)
            resolution["majority"] += 1
    return np.asarray(predictions), dict(resolution)


def evaluate_direction(
    adata: ad.AnnData,
    source: str,
    target: str,
    fold_of: dict[str, int],
    n_folds: int,
    labels: list[str],
    n_features: int,
    n_pcs: int,
    seed: int,
    assignments: pd.DataFrame | None = None,
) -> list[dict]:
    models = (*MODELS, MAPMYCELLS) if assignments is not None else MODELS
    fold_records = {model: [] for model in models}
    pooled = {
        model: {"y_true": [], "y_pred": [], "donors": [], "cell_ids": []}
        for model in models
    }

    for fold in range(n_folds):
        held_out = {donor for donor, assigned in fold_of.items() if assigned == fold}
        train_idx, test_idx = _split_indices(adata, source, target, held_out)
        assert_no_leakage(adata, train_idx, test_idx, source, target, held_out)

        train = adata[train_idx].copy()
        test = adata[test_idx].copy()
        y_train = train.obs["label"].to_numpy()
        y_test = test.obs["label"].to_numpy()
        train_classes = sorted(set(y_train))
        if len(train_classes) < 2:
            raise ValueError(
                f"Fold {fold} {source}->{target} has fewer than two training classes."
            )
        unsupported = _unsupported_classes(y_train, y_test)

        train_x, test_x, prep = preprocess_train_test(
            train, test, n_features=n_features, n_pcs=n_pcs, seed=seed
        )
        train_donors = sorted(set(train.obs["donor"]))
        test_donors = sorted(set(test.obs["donor"]))

        for model_name in models:
            if model_name == MAPMYCELLS:
                predicted, resolution = translate_assignments(
                    assignments.iloc[train_idx], y_train, assignments.iloc[test_idx]
                )
                method_audit = {"crosswalk_resolution_counts": resolution}
            else:
                model = make_model(model_name, seed=seed)
                model.fit(train_x, y_train)
                predicted = np.asarray(model.predict(test_x)).astype(str)
                method_audit = {
                    "n_genes_selected": prep["n_genes_selected"],
                    "n_pcs": prep["n_pcs"],
                    "selected_genes_sha256": hashlib.sha256(
                        "\n".join(prep["genes"]).encode()
                    ).hexdigest(),
                }
            if not set(predicted) <= set(train_classes):
                raise ValueError("Model predicted a class absent from training.")

            fold_metrics = classification_report(y_test, predicted, labels)
            fold_metrics.update(
                {
                    "fold": fold,
                    "n_train": int(train.n_obs),
                    "train_donors": train_donors,
                    "test_donors": test_donors,
                    "held_out_donors": sorted(held_out),
                    "train_classes": train_classes,
                    "unsupported_classes": unsupported,
                    **method_audit,
                }
            )
            fold_records[model_name].append(fold_metrics)
            pooled[model_name]["y_true"].append(y_test)
            pooled[model_name]["y_pred"].append(predicted)
            pooled[model_name]["donors"].append(test.obs["donor"].to_numpy())
            pooled[model_name]["cell_ids"].append(test.obs_names.to_numpy())

    results = []
    direction = f"{source}_to_{target}"
    for model_name in models:
        y_true = np.concatenate(pooled[model_name]["y_true"])
        y_pred = np.concatenate(pooled[model_name]["y_pred"])
        donors = np.concatenate(pooled[model_name]["donors"])
        cell_ids = np.concatenate(pooled[model_name]["cell_ids"])
        if len(set(cell_ids)) != len(cell_ids):
            raise ValueError("A target cell was evaluated more than once.")

        aggregate = classification_report(y_true, y_pred, labels)
        per_donor = []
        for donor in sorted(set(donors)):
            mask = donors == donor
            donor_metrics = _safe_macro(y_true[mask], y_pred[mask])
            donor_metrics.update(
                {
                    "donor": donor,
                    "fold": int(fold_of[donor]),
                    "n_test": int(mask.sum()),
                    "n_errors": int(np.sum(y_true[mask] != y_pred[mask])),
                    "labels_present": sorted(set(y_true[mask])),
                }
            )
            per_donor.append(donor_metrics)

        unsupported_any = sorted(
            {
                label
                for fold_metrics in fold_records[model_name]
                for label in fold_metrics["unsupported_classes"]
            }
        )
        results.append(
            {
                "direction": direction,
                "source_region": source,
                "target_region": target,
                "model": model_name,
                "aggregate": aggregate,
                "unsupported_classes": unsupported_any,
                "per_donor": per_donor,
                "per_fold": fold_records[model_name],
            }
        )
    return results


def run_benchmark(
    data_path: Path,
    output_path: Path,
    n_folds: int = N_FOLDS,
    n_features: int = N_FEATURES,
    n_pcs: int = N_PCS,
    seed: int = SEED,
    assignment_path: Path | None = None,
) -> dict:
    data_path = Path(data_path)
    output_path = Path(output_path)
    adata = load_dataset(data_path)
    assignments = load_assignments(assignment_path, adata.obs_names) if assignment_path else None
    regions = sorted(adata.obs["region"].unique())
    labels = sorted(adata.obs["label"].unique())
    fold_of = assign_donor_folds(adata.obs["donor"], n_folds=n_folds)
    folds = [
        {
            "fold": fold,
            "donors": sorted(donor for donor, assigned in fold_of.items() if assigned == fold),
        }
        for fold in range(n_folds)
    ]

    results = []
    for source, target in ((regions[0], regions[1]), (regions[1], regions[0])):
        results.extend(
            evaluate_direction(
                adata,
                source,
                target,
                fold_of,
                n_folds,
                labels,
                n_features,
                n_pcs,
                seed,
                assignments,
            )
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "n_folds": n_folds,
        "n_features": n_features,
        "n_pcs": n_pcs,
        "models": list(MODELS) + ([MAPMYCELLS] if assignments is not None else []),
        "data": {
            "path": str(data_path),
            "sha256": sha256_file(data_path),
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "n_donors": int(adata.obs["donor"].nunique()),
            "regions": regions,
            "labels": labels,
            "obs_columns": list(OBS_COLUMNS),
            "cell_ids_unique": True,
            "genes_ordered": True,
            "sparse_raw_counts": True,
        },
        "protocol": {
            "fold_assignment": "sorted_donor_id_round_robin",
            "train": "source-region cells whose donor is outside the entire held-out fold",
            "test": "target-region cells whose donor is in the held-out fold",
            "per_cell_normalization": f"normalize_total target_sum={TARGET_SUM:g} then log1p",
            "feature_selection": "top training-set gene variance after log-normalization",
            "scaling": "StandardScaler fit on training cells only",
            "pca": "full SVD PCA fit on training cells only",
            "directions": [f"{regions[0]}_to_{regions[1]}", f"{regions[1]}_to_{regions[0]}"],
        },
        "folds": folds,
        "results": results,
    }
    if assignment_path is not None:
        payload["protocol"]["mapmycells"] = {
            "reference": "Allen Whole Human Brain (Siletti), 2024-08-31 archive",
            "crosswalk": "source-training plurality by cluster, then supercluster, then source majority",
            "crosswalk_min_n": CROSSWALK_MIN_N,
            "assignments_sha256": sha256_file(assignment_path),
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/bounded.h5ad"))
    parser.add_argument("--output", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--n-folds", type=int, default=N_FOLDS)
    parser.add_argument("--n-features", type=int, default=N_FEATURES)
    parser.add_argument("--n-pcs", type=int, default=N_PCS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--mapmycells-assignments", type=Path)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_benchmark(
        args.data,
        args.output,
        n_folds=args.n_folds,
        n_features=args.n_features,
        n_pcs=args.n_pcs,
        seed=args.seed,
        assignment_path=args.mapmycells_assignments,
    )


if __name__ == "__main__":
    main()
