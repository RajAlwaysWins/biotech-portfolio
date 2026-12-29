"""Tests for local MapMyCells label mapping."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import mapmycells_predict as mmc


def _write_h5ad(adata: ad.AnnData, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)
    return path


def make_query_adata(
    *,
    n_cells: int = 6,
    n_genes: int = 5,
    donor: str = "H21.33.020",
    gene_ids: bool = True,
    integer_counts: bool = True,
    extra_obs: bool = True,
) -> ad.AnnData:
    rng = np.random.default_rng(0)
    values = rng.integers(0, 6, size=(n_cells, n_genes), dtype=np.int32)
    matrix = sparse.csr_matrix(values if integer_counts else values.astype(np.float64) + 0.25)
    obs = pd.DataFrame(index=pd.Index([f"MTG:cell{index}" for index in range(n_cells)], name="cell_id"))
    if extra_obs:
        obs["donor"] = donor
        obs["region"] = "MTG"
        obs["label"] = "Astrocyte"
        obs["class"] = "Non-neuronal and Non-neural"
    var = pd.DataFrame(index=pd.Index([f"GENE{index}" for index in range(n_genes)], name="gene"))
    if gene_ids:
        var["gene_ids"] = [f"ENSG{index:011d}" for index in range(n_genes)]
    return ad.AnnData(X=matrix, obs=obs, var=var)


def write_roster(path: Path, donors: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"donor_label": donors}).to_csv(path, index=False)
    return path


def test_build_query_keeps_counts_and_identifiers_only():
    adata = make_query_adata()
    query = mmc.build_query_anndata(adata)
    assert list(query.obs.columns) == []
    assert list(query.obs_names) == list(adata.obs_names)
    assert list(query.var_names) == list(adata.var["gene_ids"])
    assert sparse.issparse(query.X)
    assert np.array_equal(query.X.toarray(), adata.X.toarray())
    assert "label" not in query.obs
    assert "donor" not in query.obs
    assert "region" not in query.obs


def test_build_query_rejects_non_integer_counts_and_symbol_genes():
    with pytest.raises(ValueError, match="integer raw counts"):
        mmc.build_query_anndata(make_query_adata(integer_counts=False))
    with pytest.raises(ValueError, match="Ensembl"):
        mmc.build_query_anndata(make_query_adata(gene_ids=False))


def test_query_h5ad_roundtrip_has_no_sea_obs(tmp_path):
    query = mmc.build_query_anndata(make_query_adata())
    path = mmc.write_query_h5ad(query, tmp_path / "query.h5ad")
    loaded = ad.read_h5ad(path)
    assert list(loaded.obs.columns) == []
    assert all(str(name).startswith("ENSG") for name in loaded.var_names)


def test_donor_rosters_are_disjoint_and_query_donors_must_be_in_sea():
    whb = {f"H18.30.00{index}" for index in range(1, 5)}
    sea = {f"H21.33.{index:03d}" for index in range(84)}
    report = mmc.compare_reference_and_query_rosters(whb, sea)
    assert report["n_whb_donors"] == 4
    assert report["n_sea_donors"] == 84
    assert report["intersection"] == []
    mmc.validate_query_donors(["H21.33.000"], sea, whb)
    with pytest.raises(ValueError, match="missing from the SEA-AD roster"):
        mmc.validate_query_donors(["H18.30.001"], sea, whb)
    with pytest.raises(ValueError, match="intersect"):
        mmc.compare_reference_and_query_rosters(
            {"H18.30.001", "H18.30.002", "H19.30.001", "H21.33.000"},
            sea,
        )


def test_pinned_public_rosters_match_lead_counts():
    whb_path = mmc.DEFAULT_WHB_DONOR_PATH
    sea_path = mmc.DEFAULT_SEA_DONOR_PATH
    if not whb_path.is_file() or not sea_path.is_file():
        pytest.skip("Pinned donor roster CSVs are not cached yet.")
    report = mmc.compare_reference_and_query_rosters(
        mmc.load_donor_roster(whb_path),
        mmc.load_donor_roster(sea_path),
    )
    assert report["whb_donors"] == ["H18.30.001", "H18.30.002", "H19.30.001", "H19.30.002"]
    assert "H21.33.020" in report["sea_donors"]
    assert report["disjoint"] is True


def test_incomplete_stats_use_the_compact_download(tmp_path, monkeypatch):
    path = tmp_path / "precomputed_stats.siletti.training.h5"
    path.write_bytes(b"partial")
    destination = tmp_path / "mapping.h5"
    downloads = []

    def fetch(path):
        downloads.append(path)
        return path

    monkeypatch.setattr(mmc, "fetch_mapping_stats_from_s3", fetch)
    assert mmc.ensure_mapping_stats(path, destination) == destination
    assert downloads == [destination]


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_small_reference_download_cleans_up_and_retries(tmp_path, monkeypatch, failure):
    destination = tmp_path / "roster.csv"
    destination.write_bytes(b"existing")
    other_stage = tmp_path / ".roster.csv.concurrent.part"
    other_stage.write_bytes(b"another writer")

    class InterruptedResponse(BytesIO):
        def read(self, size):
            if self.tell():
                raise failure("interrupted response")
            return super().read(1)

    responses = iter([InterruptedResponse(b"abc"), BytesIO(b"abc")])
    monkeypatch.setattr(mmc.urllib.request, "urlopen", lambda *args, **kwargs: next(responses))
    with pytest.raises(failure, match="interrupted response"):
        mmc.download_pinned_file("https://example.invalid/roster", destination, expected_bytes=3)
    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.glob("*.part")) == [other_stage]

    mmc.download_pinned_file("https://example.invalid/roster", destination, expected_bytes=3)
    assert destination.read_bytes() == b"abc"
    assert other_stage.read_bytes() == b"another writer"
    assert list(tmp_path.glob("*.part")) == [other_stage]


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt, ValueError])
def test_compact_download_validates_before_promotion_and_retries(tmp_path, monkeypatch, failure):
    destination = tmp_path / "compact.h5"
    destination.write_bytes(b"previous destination")
    other_stage = tmp_path / ".compact.h5.concurrent.part"
    other_stage.write_bytes(b"another writer")
    source = tmp_path / "source.h5"
    matrix = np.array([[1.0], [2.0]], dtype="<f8")
    with h5py.File(source, "w") as handle:
        for name, value in {
            "metadata": {"config": {"h5ad_path_list": ["WHB-10Xv3/20240330/example.h5ad"]}},
            "cluster_to_row": {"a": 0, "b": 1},
            "col_names": ["gene"],
            "taxonomy_tree": {},
        }.items():
            handle.create_dataset(name, data=np.bytes_(json.dumps(value)))
        handle.create_dataset("n_cells", data=[3, 4])
    chunks = [
        {"index": i, "offset": (i, 0), "byte_offset": i * 8, "size": 8} for i in range(2)
    ]
    remote = {
        "chunks": chunks, "n_chunks": 2, "sum_bytes": 16, "sum_span": (0, 15),
        "sum_compression": None, "source_matrices": ["WHB-10Xv3/20240330/example.h5ad"],
        "version_id": "fixture",
    }
    monkeypatch.setattr(mmc, "inspect_remote_mapping_stats", lambda url: remote)
    monkeypatch.setattr(mmc, "open_s3_range_reader", lambda url: source)
    monkeypatch.setattr(mmc, "EXPECTED_SUM_SHAPE", matrix.shape)
    monkeypatch.setattr(mmc, "EXPECTED_SUM_CHUNKS", (1, 1))

    def read_range(url, start, end, timeout):
        if failure is ValueError:
            return np.array([np.nan], dtype="<f8").tobytes()
        if start:
            raise failure("interrupted chunk")
        return matrix.tobytes()[start : end + 1]

    monkeypatch.setattr(mmc, "s3_read_range", read_range)
    with pytest.raises(failure, match="non-finite" if failure is ValueError else "interrupted chunk"):
        mmc.fetch_mapping_stats_from_s3(destination, n_workers=1)
    assert destination.read_bytes() == b"previous destination"
    assert list(tmp_path.glob("*.part")) == [other_stage]

    monkeypatch.setattr(
        mmc, "s3_read_range", lambda url, start, end, timeout: matrix.tobytes()[start : end + 1]
    )
    assert mmc.fetch_mapping_stats_from_s3(destination, n_workers=1) == destination
    with h5py.File(destination, "r") as handle:
        np.testing.assert_array_equal(handle["sum"][()], matrix)
    assert other_stage.read_bytes() == b"another writer"
    assert list(tmp_path.glob("*.part")) == [other_stage]


def test_extract_mapping_stats_copies_only_required_datasets(tmp_path):
    src = tmp_path / "full.h5"
    dst = tmp_path / "mapping.h5"
    with h5py.File(src, "w") as handle:
        handle.create_dataset("metadata", data=np.bytes_(b"{}"))
        handle.create_dataset("cluster_to_row", data=np.bytes_(b"{}"))
        handle.create_dataset("col_names", data=np.bytes_(b"[]"))
        handle.create_dataset("taxonomy_tree", data=np.bytes_(b"{}"))
        handle.create_dataset("n_cells", data=np.array([1, 2], dtype=np.int32))
        handle.create_dataset("sum", data=np.ones((2, 3), dtype=np.float64))
        handle.create_dataset("sumsq", data=np.ones((2, 3), dtype=np.float64))
        handle.create_dataset("ge1", data=np.ones((2, 3), dtype=np.int32))
    mmc.extract_mapping_stats(src, dst)
    with h5py.File(dst, "r") as handle:
        assert set(handle.keys()) == set(mmc.MAPPING_STATS_DATASETS)
        assert "sumsq" not in handle
        assert "ge1" not in handle
        np.testing.assert_array_equal(handle["sum"][()], np.ones((2, 3)))


def test_assignments_from_extended_json_and_csv(tmp_path):
    extended = {
        "taxonomy_tree": {
            "name_mapper": {
                "CCN202210140_SUPC": {"CS202210140_1": {"name": "Astro-Epen"}},
                "CCN202210140_CLUS": {"CS202210140_10": {"name": "Astro_1"}},
                "CCN202210140_SUBC": {"CS202210140_100": {"name": "Astro_1_a"}},
            }
        },
        "results": [
            {
                "cell_id": "MTG:cell1",
                "CCN202210140_SUPC": {
                    "assignment": "CS202210140_1",
                    "bootstrapping_probability": 0.9,
                },
                "CCN202210140_CLUS": {
                    "assignment": "CS202210140_10",
                    "bootstrapping_probability": 0.8,
                },
                "CCN202210140_SUBC": {
                    "assignment": "CS202210140_100",
                    "bootstrapping_probability": 0.7,
                },
            },
            {
                "cell_id": "MTG:cell0",
                "CCN202210140_SUPC": {
                    "assignment": "CS202210140_1",
                    "bootstrapping_probability": 1.0,
                },
                "CCN202210140_CLUS": {
                    "assignment": "CS202210140_10",
                    "bootstrapping_probability": 1.0,
                },
                "CCN202210140_SUBC": {
                    "assignment": "CS202210140_100",
                    "bootstrapping_probability": 1.0,
                },
            },
        ],
    }
    json_path = tmp_path / "mapping.extended.json"
    json_path.write_text(json.dumps(extended), encoding="utf-8")
    frame = mmc.assignments_from_extended_json(json_path)
    assert list(frame["cell_id"]) == ["MTG:cell0", "MTG:cell1"]
    assert list(frame["supercluster"]) == ["Astro-Epen", "Astro-Epen"]
    assert list(frame["cluster"]) == ["Astro_1", "Astro_1"]
    assert list(frame["subcluster"]) == ["Astro_1_a", "Astro_1_a"]
    out = mmc.write_assignments(frame, tmp_path / "assignments.csv")
    loaded = pd.read_csv(out)
    assert list(loaded.columns)[:4] == ["cell_id", "supercluster", "cluster", "subcluster"]

    csv_path = tmp_path / "mapping.raw.csv"
    csv_path.write_text(
        "\n".join(
            [
                "# metadata = mapping.extended.json",
                '# taxonomy hierarchy = ["CCN202210140_SUPC", "CCN202210140_CLUS", "CCN202210140_SUBC"]',
                '# readable taxonomy hierarchy = ["supercluster", "cluster", "subcluster"]',
                "cell_id,supercluster_label,supercluster_name,supercluster_bootstrapping_probability,"
                "cluster_label,cluster_name,cluster_bootstrapping_probability,"
                "subcluster_label,subcluster_name,subcluster_bootstrapping_probability,subcluster_alias",
                "MTG:cell0,CS202210140_1,Astro-Epen,1.0,CS202210140_10,Astro_1,1.0,"
                "CS202210140_100,Astro_1_a,1.0,100",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = mmc.parse_mapper_csv(csv_path)
    assert parsed.loc[0, "cluster"] == "Astro_1"
    assert parsed.loc[0, "subcluster_label"] == "CS202210140_100"


def test_run_prediction_prepare_only_validates_donors_and_writes_query(tmp_path, monkeypatch):
    query_path = _write_h5ad(make_query_adata(), tmp_path / "bounded.h5ad")
    stats_path = tmp_path / "precomputed_stats.siletti.training.h5"
    with h5py.File(stats_path, "w") as handle:
        handle.create_dataset("metadata", data=np.bytes_(b"{}"))
        handle.create_dataset("cluster_to_row", data=np.bytes_(b"{}"))
        handle.create_dataset("col_names", data=np.bytes_(b"[]"))
        handle.create_dataset("taxonomy_tree", data=np.bytes_(b"{}"))
        handle.create_dataset("n_cells", data=np.array([1], dtype=np.int32))
        handle.create_dataset("sum", data=np.ones((1, 2), dtype=np.float64))
    markers = tmp_path / "markers.json"
    markers.write_text("{}", encoding="utf-8")
    whb = write_roster(tmp_path / "whb.csv", ["H18.30.001", "H18.30.002", "H19.30.001", "H19.30.002"])
    sea = write_roster(tmp_path / "sea.csv", [f"H21.33.{index:03d}" for index in range(84)])

    monkeypatch.setattr(mmc, "STATS_BYTES", stats_path.stat().st_size)
    monkeypatch.setattr(mmc, "ensure_small_reference_files", lambda *args, **kwargs: None)
    query_h5ad = tmp_path / "query.raw_counts.h5ad"
    mmc.run_prediction(
        query_path=query_path,
        assignments_path=tmp_path / "assignments.csv",
        stats_path=stats_path,
        mapping_stats_path=tmp_path / "mapping.stats.h5",
        markers_path=markers,
        whb_donor_path=whb,
        sea_donor_path=sea,
        query_h5ad_path=query_h5ad,
        audit_path=tmp_path / "audit.json",
        skip_mapping=True,
    )
    audit = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert audit["donors"]["n_whb_donors"] == 4
    assert audit["donors"]["n_sea_donors"] == 84
    assert audit["donors"]["query_donors"] == ["H21.33.020"]
    assert audit["mapper"]["normalization"] == "raw"
    assert audit["mapper"]["bootstrap_factor"] == 0.5
    loaded = ad.read_h5ad(query_h5ad)
    assert list(loaded.obs.columns) == []
    assert list(loaded.var_names) == [f"ENSG{index:011d}" for index in range(5)]


def test_cli_defaults():
    args = mmc.parse_args([])
    assert args.query == mmc.DEFAULT_QUERY_PATH
    assert args.output == mmc.DEFAULT_ASSIGNMENTS_PATH
    assert args.query.name == "bounded.h5ad"
    assert args.output.name == "assignments.csv"
    assert args.n_processors == 4


def test_h5py_range_reader_reads_chunked_sum(tmp_path):
    src = tmp_path / "full.h5"
    matrix = np.arange(20, dtype=np.float64).reshape(4, 5)
    with h5py.File(src, "w") as handle:
        handle.create_dataset("metadata", data=np.bytes_(b'{"config":{"h5ad_path_list":["WHB-10Xv3/20240330/x.h5ad"]}}'))
        handle.create_dataset("cluster_to_row", data=np.bytes_(b"{}"))
        handle.create_dataset("col_names", data=np.bytes_(b"[]"))
        handle.create_dataset("taxonomy_tree", data=np.bytes_(b"{}"))
        handle.create_dataset("n_cells", data=np.array([1, 2, 3, 4], dtype=np.int64))
        handle.create_dataset("sum", data=matrix, chunks=(2, 5))
        handle.create_dataset("sumsq", data=matrix)
    blob = src.read_bytes()

    def read_range(start, end):
        return blob[start : end + 1]

    reader = mmc.RangeReader(len(blob), read_range, block_size=64)
    with h5py.File(reader, "r") as handle:
        assert set(mmc.MAPPING_STATS_DATASETS) <= set(handle.keys())
        assert handle["sum"].chunks == (2, 5)
        assert handle["sum"].compression is None
        info = handle["sum"].id.get_chunk_info(0)
        assert info.filter_mask == 0
        np.testing.assert_array_equal(handle["sum"][()], matrix)
        raw = blob[info.byte_offset : info.byte_offset + info.size]
        copied = tmp_path / "copy.h5"
        with h5py.File(copied, "w") as dst:
            out = dst.create_dataset("sum", shape=(4, 5), dtype="<f8", chunks=(2, 5))
            out.id.write_direct_chunk(info.chunk_offset, raw)
            np.testing.assert_array_equal(out[0:2, :], matrix[0:2, :])


def test_mapping_stats_validation_requires_sum_and_n_cells(tmp_path):
    path = tmp_path / "mapping.h5"
    with h5py.File(path, "w") as handle:
        for name in ("metadata", "cluster_to_row", "col_names", "taxonomy_tree"):
            handle.create_dataset(name, data=np.bytes_(b"{}"))
        handle.create_dataset("n_cells", data=np.array([3, 4], dtype=np.int64))
        handle.create_dataset("sum", data=np.ones((2, 5), dtype=np.float64))
    assert mmc.mapping_stats_are_valid(path) is True
    bad = tmp_path / "bad.h5"
    with h5py.File(bad, "w") as handle:
        handle.create_dataset("sum", data=np.ones((2, 5)))
    assert mmc.mapping_stats_are_valid(bad) is False


def test_mapper_config_matches_official_whb_settings(tmp_path):
    config = mmc.mapper_config(
        tmp_path / "query.h5ad",
        tmp_path / "stats.h5",
        tmp_path / "markers.json",
        tmp_path / "out.json",
        tmp_path / "out.csv",
        tmp_path / "out.log",
        tmp_path / "tmp",
    )
    assert config["cloud_safe"] is False
    assert config["type_assignment"]["normalization"] == "raw"
    assert config["type_assignment"]["bootstrap_factor"] == 0.5
    assert config["type_assignment"]["rng_seed"] == mmc.RNG_SEED
    assert config["query_markers"]["serialized_lookup"].endswith("markers.json")
