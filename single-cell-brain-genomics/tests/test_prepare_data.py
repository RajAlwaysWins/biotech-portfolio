"""Checks for the bounded SEA-AD count-matrix adapter."""

import hashlib
from io import BytesIO

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import prepare_data
from prepare_data import REGIONS, donor_object_name, subset_donor_object, verify_gene_alignment


def test_final_nuclei_selection_uses_qc_and_raw_counts(tmp_path):
    donor = "D1"
    source = tmp_path / donor_object_name(REGIONS[0], donor)
    data = ad.AnnData(
        X=sparse.csr_matrix(np.full((5, 2), 0.5)),
        obs=pd.DataFrame(
            {
                "Donor ID": donor,
                "Brain Region": "MTG",
                "Subclass": ["A", "A", "A", "B", "B"],
                "Used in analysis": [True, False, True, True, True],
            },
            index=["b", "a", "c", "e", "d"],
        ),
        var=pd.DataFrame({"gene_ids": ["ENSG00001", "ENSG00002"]}, index=["G1", "G2"]),
    )
    data.layers["UMIs"] = sparse.csr_matrix(np.arange(1, 11).reshape(5, 2))
    data.write_h5ad(source)

    subset, audit = subset_donor_object(source, REGIONS[0], donor, cap=1)
    assert list(subset.obs_names) == ["MTG:b", "MTG:d"]
    assert list(subset.obs.columns) == ["donor", "region", "label"]
    assert list(subset.var["gene_ids"]) == ["ENSG00001", "ENSG00002"]
    np.testing.assert_array_equal(subset.X.toarray(), [[1, 2], [9, 10]])
    assert audit["retained_label_counts"] == {"A": 1, "B": 1}

    with pytest.raises(ValueError, match="donor"):
        subset_donor_object(source, REGIONS[0], "other-donor", cap=1)


def test_identical_symbols_cannot_hide_different_gene_identifiers():
    first = {"gene_names": ["G"], "gene_ids": ["ENSG00001"]}
    second = {"gene_names": ["G"], "gene_ids": ["ENSG00002"]}
    with pytest.raises(ValueError, match="Ensembl gene IDs"):
        verify_gene_alignment([first, second])


@pytest.mark.parametrize("initial", [None, b"old!"])
def test_pinned_download_checks_digest_before_replacing_cache(tmp_path, monkeypatch, initial):
    path = tmp_path / "counts.h5ad"
    if initial is not None:
        path.write_bytes(initial)
    monkeypatch.setattr(prepare_data, "PROJECT_ROOT", tmp_path)
    responses = iter([b"bad!", b"good"])
    monkeypatch.setattr(
        prepare_data, "http_request", lambda *args, **kwargs: BytesIO(next(responses))
    )
    expected = hashlib.sha256(b"good").hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_data.download_file("https://example.invalid/counts", path, 4, expected)
    assert (path.read_bytes() if path.exists() else None) == initial
    assert not list(tmp_path.glob("*.part"))

    result = prepare_data.download_file("https://example.invalid/counts", path, 4, expected)
    assert path.read_bytes() == b"good"
    assert result["sha256"] == expected
    assert not result["reused_existing"]
    assert not list(tmp_path.glob("*.part"))
