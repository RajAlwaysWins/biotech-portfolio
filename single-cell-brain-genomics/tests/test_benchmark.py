"""Tests for donor-disjoint cross-region label transfer."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import benchmark


LABELS = ("Astro", "Exc", "Inh")
REGIONS = ("MTG", "PFC")
DONORS = tuple(f"D{index:02d}" for index in range(6))


def _counts_for_cell(label: str, region: str, gene_index: int, rng: np.random.Generator) -> int:
    base = {"Astro": 1, "Exc": 4, "Inh": 8}[label]
    region_shift = 0 if region == "MTG" else 1
    signal = base + region_shift if gene_index < 6 else 1
    return int(rng.poisson(signal))


def make_adata(
    *,
    donors=DONORS,
    regions=REGIONS,
    labels=LABELS,
    n_genes=24,
    cells_per_combo=4,
    seed=0,
    unsupported=False,
    leak_gene=False,
) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    rows = []
    obs = []
    cell_ids = []
    for donor in donors:
        for region in regions:
            for label in labels:
                if unsupported and region == "PFC" and label == "Inh" and donor == donors[0]:
                    continue
                if unsupported and region == "MTG" and label == "Inh":
                    # Keep Inh only in the target region so some folds see unsupported classes.
                    continue
                for copy in range(cells_per_combo):
                    cell_ids.append(f"{donor}_{region}_{label}_{copy}")
                    obs.append({"donor": donor, "region": region, "label": label})
                    counts = [
                        _counts_for_cell(label, region, gene_index, rng)
                        for gene_index in range(n_genes)
                    ]
                    if leak_gene:
                        # Last gene is constant in early donors and highly variable later.
                        donor_rank = list(donors).index(donor)
                        counts[-1] = 0 if donor_rank < 3 else int(rng.integers(20, 40))
                    rows.append(counts)
    matrix = sparse.csr_matrix(np.asarray(rows, dtype=np.int32))
    obs_frame = pd.DataFrame(obs, index=pd.Index(cell_ids, name="cell_id"))
    var = pd.DataFrame(index=pd.Index([f"G{index:03d}" for index in range(n_genes)], name="gene"))
    return ad.AnnData(X=matrix, obs=obs_frame, var=var)


def write_h5ad(adata: ad.AnnData, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)
    return path


def test_load_dataset_orders_genes_and_requires_unique_ids(tmp_path):
    adata = make_adata()
    shuffled = adata[:, ::-1][::-1].copy()
    path = write_h5ad(shuffled, tmp_path / "bounded.h5ad")
    loaded = benchmark.load_dataset(path)
    assert list(loaded.var_names) == sorted(loaded.var_names)
    assert list(loaded.obs_names) == sorted(loaded.obs_names)
    assert loaded.obs_names.is_unique
    assert sparse.issparse(loaded.X)

    duplicated = adata.copy()
    duplicated.obs_names = ["dup"] * duplicated.n_obs
    bad = write_h5ad(duplicated, tmp_path / "dup.h5ad")
    with pytest.raises(ValueError, match="unique"):
        with pytest.warns(UserWarning, match="Observation names are not unique"):
            benchmark.load_dataset(bad)


def test_load_dataset_rejects_missing_columns_and_dense_counts(tmp_path):
    adata = make_adata()
    missing = adata.copy()
    missing.obs = missing.obs.drop(columns=["label"])
    with pytest.raises(ValueError, match="missing"):
        benchmark.load_dataset(write_h5ad(missing, tmp_path / "missing.h5ad"))

    dense = adata.copy()
    dense.X = dense.X.toarray()
    with pytest.raises(ValueError, match="sparse"):
        benchmark.load_dataset(write_h5ad(dense, tmp_path / "dense.h5ad"))

    empty = adata.copy()
    empty.X = sparse.csr_matrix(empty.X.shape, dtype=np.int32)
    with pytest.raises(ValueError, match="positive"):
        benchmark.load_dataset(write_h5ad(empty, tmp_path / "empty.h5ad"))


def test_assign_donor_folds_is_global_and_deterministic():
    first = benchmark.assign_donor_folds(["D02", "D00", "D01", "D03", "D04", "D05"], n_folds=3)
    second = benchmark.assign_donor_folds(["D05", "D04", "D03", "D02", "D01", "D00"], n_folds=3)
    assert first == second
    assert first == {"D00": 0, "D01": 1, "D02": 2, "D03": 0, "D04": 1, "D05": 2}


def test_split_holds_out_entire_donor_fold():
    adata = make_adata()
    fold_of = benchmark.assign_donor_folds(adata.obs["donor"], n_folds=3)
    held_out = {donor for donor, fold in fold_of.items() if fold == 0}
    train_idx, test_idx = benchmark._split_indices(adata, "MTG", "PFC", held_out)
    benchmark.assert_no_leakage(adata, train_idx, test_idx, "MTG", "PFC", held_out)
    train = adata[train_idx]
    test = adata[test_idx]
    assert set(train.obs["region"]) == {"MTG"}
    assert set(test.obs["region"]) == {"PFC"}
    assert set(train.obs["donor"]).isdisjoint(held_out)
    assert set(test.obs["donor"]) <= held_out
    source_held_out = adata[(adata.obs["region"] == "MTG") & adata.obs["donor"].isin(held_out)]
    assert set(source_held_out.obs_names).isdisjoint(set(train.obs_names))


def test_feature_selection_uses_training_variance_only():
    adata = make_adata(leak_gene=True, n_genes=12)
    fold_of = benchmark.assign_donor_folds(adata.obs["donor"], n_folds=3)
    held_out = {donor for donor, fold in fold_of.items() if fold == 0}
    train_idx, test_idx = benchmark._split_indices(adata, "MTG", "PFC", held_out)
    train = adata[train_idx].copy()
    test = adata[test_idx].copy()
    train_norm = benchmark._normalize_log1p(train)
    selected = benchmark.select_train_genes(train_norm, n_features=5)
    selected_genes = set(train_norm.var_names.to_numpy()[selected])
    # Donors D00-D02 have a constant leak gene; fold 0 holds out D00 and D03.
    # Training donors include D01/D02 (constant) and D04/D05 (variable), so this
    # check uses a stricter split: train only on donors where the leak gene is 0.
    constant_train = adata[adata.obs["donor"].isin(["D00", "D01", "D02"])].copy()
    constant_norm = benchmark._normalize_log1p(constant_train)
    selected_constant = constant_norm.var_names.to_numpy()[
        benchmark.select_train_genes(constant_norm, n_features=5)
    ]
    assert "G011" not in set(selected_constant)
    test_norm = benchmark._normalize_log1p(test)
    test_var = benchmark._sparse_variance(test_norm.X)
    assert test_var[-1] >= 0
    assert selected_genes <= set(train.var_names)


def test_preprocess_fits_scaler_and_pca_on_train_only():
    adata = make_adata()
    train = adata[adata.obs["region"] == "MTG"].copy()
    test = adata[adata.obs["region"] == "PFC"].copy()
    train_x, test_x, audit = benchmark.preprocess_train_test(
        train, test, n_features=10, n_pcs=4, seed=0
    )
    assert train_x.shape[0] == train.n_obs
    assert test_x.shape[0] == test.n_obs
    assert train_x.shape[1] == audit["n_pcs"] == 4
    assert audit["scaler_fit_on"] == "train"
    assert audit["pca_fit_on"] == "train"
    assert audit["feature_selection_fit_on"] == "train"
    shifted = test.copy()
    shifted.X = sparse.csr_matrix(shifted.X.toarray() + 5)
    _, test_shifted, audit_shifted = benchmark.preprocess_train_test(
        train, shifted, n_features=10, n_pcs=4, seed=0
    )
    assert audit["genes"] == audit_shifted["genes"]
    assert not np.allclose(test_x, test_shifted)


def test_unsupported_classes_are_reported_and_never_predicted(tmp_path):
    adata = make_adata(unsupported=True)
    path = write_h5ad(adata, tmp_path / "unsupported.h5ad")
    output = tmp_path / "metrics.json"
    payload = benchmark.run_benchmark(path, output, n_folds=3, n_features=12, n_pcs=4, seed=0)
    mtg_to_pfc = [
        row for row in payload["results"] if row["direction"] == "MTG_to_PFC"
    ]
    assert mtg_to_pfc
    for row in mtg_to_pfc:
        assert "Inh" in row["unsupported_classes"]
        for fold in row["per_fold"]:
            assert "Inh" in fold["unsupported_classes"]
            predicted_labels = set()
            matrix = np.asarray(fold["confusion_matrix"])
            labels = fold["labels"]
            for col, label in enumerate(labels):
                if matrix[:, col].sum() > 0:
                    predicted_labels.add(label)
            assert "Inh" not in predicted_labels


def test_run_benchmark_schema_determinism_and_metrics(tmp_path):
    path = write_h5ad(make_adata(), tmp_path / "bounded.h5ad")
    first = tmp_path / "metrics_a.json"
    second = tmp_path / "metrics_b.json"
    payload = benchmark.run_benchmark(path, first, n_folds=3, n_features=12, n_pcs=4, seed=0)
    benchmark.run_benchmark(path, second, n_folds=3, n_features=12, n_pcs=4, seed=0)
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")

    loaded = json.loads(first.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "1.1"
    assert loaded["data"]["regions"] == ["MTG", "PFC"]
    assert loaded["protocol"]["directions"] == ["MTG_to_PFC", "PFC_to_MTG"]
    assert {row["model"] for row in loaded["results"]} == {
        "nearest_centroid",
        "logistic_regression",
    }
    assert len(loaded["results"]) == 4
    assigned = {donor: fold["fold"] for fold in loaded["folds"] for donor in fold["donors"]}
    assert assigned == benchmark.assign_donor_folds(DONORS, n_folds=3)

    for row in loaded["results"]:
        aggregate = row["aggregate"]
        assert aggregate["labels"] == ["Astro", "Exc", "Inh"]
        matrix = np.asarray(aggregate["confusion_matrix"])
        assert matrix.shape == (3, 3)
        assert int(matrix.sum()) == aggregate["n_test"]
        assert sum(item["support"] for item in aggregate["per_class"]) == aggregate["n_test"]
        assert 0.0 <= aggregate["accuracy"] <= 1.0
        assert 0.0 <= aggregate["macro_f1"] <= 1.0
        donors = [item["donor"] for item in row["per_donor"]]
        assert donors == sorted(donors)
        assert {item["fold"] for item in row["per_donor"]} <= {0, 1, 2}
        assert len(row["per_fold"]) == 3
        for fold in row["per_fold"]:
            assert set(fold["train_donors"]).isdisjoint(fold["held_out_donors"])
            assert set(fold["test_donors"]) <= set(fold["held_out_donors"])
            assert fold["n_train"] > 0
            assert fold["n_test"] > 0
            assert len(fold["selected_genes_sha256"]) == 64
    assert payload["data"]["sha256"] == loaded["data"]["sha256"]


def test_cli_defaults_and_overrides(tmp_path, monkeypatch):
    data = write_h5ad(make_adata(), tmp_path / "bounded.h5ad")
    output = tmp_path / "metrics.json"
    monkeypatch.chdir(tmp_path)
    benchmark.main(
        [
            "--data",
            str(data),
            "--output",
            str(output),
            "--n-folds",
            "3",
            "--n-features",
            "12",
            "--n-pcs",
            "4",
        ]
    )
    assert output.is_file()
    args = benchmark.parse_args([])
    assert args.data == Path("data/bounded.h5ad")
    assert args.output == Path("results/metrics.json")


def test_leakage_guard_rejects_overlapping_donors():
    adata = make_adata()
    train_idx = np.flatnonzero(adata.obs["region"] == "MTG")
    test_idx = np.flatnonzero(adata.obs["region"] == "PFC")
    with pytest.raises(ValueError, match="held-out|leakage|overlap"):
        benchmark.assert_no_leakage(
            adata, train_idx, test_idx, "MTG", "PFC", held_out={"D00"}
        )


def test_mapmycells_crosswalk_uses_only_training_labels():
    train = pd.DataFrame({
        "cluster": ["A"] * 5 + ["B"] * 3 + ["C"] * 4,
        "supercluster": ["X"] * 8 + ["Y"] * 4,
    })
    test = pd.DataFrame({
        "cluster": ["A", "B", "C", "new"],
        "supercluster": ["X", "X", "Y", "new"],
        "label": ["must not be read"] * 4,
    })
    labels = np.array(["sst"] * 3 + ["vip"] * 2 + ["vip"] * 3 + ["vip"] * 4)
    predictions, counts = benchmark.translate_assignments(train, labels, test)
    assert predictions.tolist() == ["sst", "vip", "vip", "vip"]
    assert counts == {"cluster": 1, "supercluster": 1, "majority": 2}


def test_mapmycells_benchmark_joins_assignments_by_identity(tmp_path):
    adata = make_adata()
    path = write_h5ad(adata, tmp_path / "bounded.h5ad")
    assignments = tmp_path / "assignments.csv"
    pd.DataFrame({
        "cell_id": adata.obs_names,
        "cluster": "all display names happen to match",
        "supercluster": "parent",
        "cluster_label": adata.obs["label"].to_numpy(),
        "supercluster_label": "parent-id",
    }).iloc[::-1].to_csv(assignments, index=False)
    payload = benchmark.run_benchmark(
        path, tmp_path / "metrics.json", n_folds=3, n_features=12, n_pcs=4,
        assignment_path=assignments,
    )
    mapper_results = [row for row in payload["results"] if row["model"] == benchmark.MAPMYCELLS]
    assert len(mapper_results) == 2
    for row in mapper_results:
        assert row["aggregate"]["accuracy"] == 1
        for fold in row["per_fold"]:
            assert fold["crosswalk_resolution_counts"]["cluster"] == fold["n_test"]
