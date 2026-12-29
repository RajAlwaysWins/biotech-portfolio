"""Map bounded SEA-AD nuclei onto the Allen Siletti WHB taxonomy with MapMyCells.

The query matrix is rebuilt from raw counts plus cell and gene identifiers only.
SEA-AD obs labels are used solely to confirm donor membership against the public
SEA-AD roster; they are never passed to the mapper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MAPMYCELLS_DIR = DATA_DIR / "mapmycells"

DEFAULT_QUERY_PATH = DATA_DIR / "bounded.h5ad"
DEFAULT_ASSIGNMENTS_PATH = MAPMYCELLS_DIR / "assignments.csv"
DEFAULT_STATS_PATH = MAPMYCELLS_DIR / "precomputed_stats.siletti.training.h5"
DEFAULT_MAPPING_STATS_PATH = MAPMYCELLS_DIR / "precomputed_stats.siletti.training.mapping.h5"
DEFAULT_MARKERS_PATH = MAPMYCELLS_DIR / "query_markers.n10.20240221800.json"
DEFAULT_WHB_DONOR_PATH = MAPMYCELLS_DIR / "donor.WHB-10Xv3.20240330.csv"
DEFAULT_SEA_DONOR_PATH = MAPMYCELLS_DIR / "donor.SEA-AD-Multiregion-10X.20260801.csv"
DEFAULT_QUERY_H5AD_PATH = MAPMYCELLS_DIR / "query.raw_counts.h5ad"
DEFAULT_EXTENDED_PATH = MAPMYCELLS_DIR / "mapping.extended.json"
DEFAULT_MAPPER_CSV_PATH = MAPMYCELLS_DIR / "mapping.raw.csv"
DEFAULT_LOG_PATH = MAPMYCELLS_DIR / "mapping.log"
DEFAULT_TMP_DIR = MAPMYCELLS_DIR / "tmp"
DEFAULT_AUDIT_PATH = MAPMYCELLS_DIR / "audit.json"

ABC_S3 = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com"
STATS_VERSION_ID = "QNhz4bmmKT184FuN.ug6kyddGswwBGCD"
MARKERS_VERSION_ID = "kopfGMGhSJu5DY53v1KSBUp.GjFxuPBs"
WHB_DONOR_VERSION_ID = "PzSwmqeC4BNh8hPTyA.O4WCwo7aYECH8"
SEA_DONOR_VERSION_ID = "0aKRdb6sqyzUKTGN0SlWKOkVbWt0xcol"

STATS_URL = (
    f"{ABC_S3}/mapmycells/WHB-10Xv3/20240831/"
    f"precomputed_stats.siletti.training.h5?versionId={STATS_VERSION_ID}"
)
MARKERS_URL = (
    f"{ABC_S3}/mapmycells/WHB-10Xv3/20240831/"
    f"query_markers.n10.20240221800.json?versionId={MARKERS_VERSION_ID}"
)
WHB_DONOR_URL = (
    f"{ABC_S3}/metadata/WHB-10Xv3/20240330/donor.csv?versionId={WHB_DONOR_VERSION_ID}"
)
SEA_DONOR_URL = (
    f"{ABC_S3}/metadata/SEA-AD-Multiregion-10X/20260801/"
    f"donor.csv?versionId={SEA_DONOR_VERSION_ID}"
)

STATS_BYTES = 8_724_563_136
MARKERS_BYTES = 2_090_976
WHB_DONOR_BYTES = 300
SEA_DONOR_BYTES = 17_084
EXPECTED_WHB_DONORS = 4
EXPECTED_SEA_DONORS = 84

MAPPER_VERSION = "1.7.5"
MAPPER_COMMIT = "5c4998810ea64b98f0bb45834508e8d8a53e0ab2"
TAXONOMY_ID = "CCN202210140"
NORMALIZATION = "raw"
BOOTSTRAP_FACTOR = 0.5
BOOTSTRAP_ITERATIONS = 100
RNG_SEED = 11235813
N_PROCESSORS = 4

TAXONOMY_LEVELS = (
    ("supercluster", "CCN202210140_SUPC"),
    ("cluster", "CCN202210140_CLUS"),
    ("subcluster", "CCN202210140_SUBC"),
)
ASSIGNMENT_COLUMNS = (
    "cell_id",
    "supercluster",
    "cluster",
    "subcluster",
    "supercluster_label",
    "cluster_label",
    "subcluster_label",
    "supercluster_name",
    "cluster_name",
    "subcluster_name",
    "supercluster_bootstrapping_probability",
    "cluster_bootstrapping_probability",
    "subcluster_bootstrapping_probability",
)
MAPPING_STATS_DATASETS = (
    "metadata",
    "cluster_to_row",
    "col_names",
    "taxonomy_tree",
    "n_cells",
    "sum",
)
STATS_RELEASE = "WHB-10Xv3/20240831"
STATS_SOURCE_MATRICES = (
    "WHB-10Xv3/20240330/WHB-10Xv3-Neurons-raw.h5ad",
    "WHB-10Xv3/20240330/WHB-10Xv3-Nonneurons-raw.h5ad",
)
EXPECTED_SUM_SHAPE = (3313, 59357)
EXPECTED_SUM_CHUNKS = (331, 59357)
EXPECTED_SUM_N_CHUNKS = 11
EXPECTED_SUM_CHUNK_BYTES = 157177336
EXPECTED_SUM_SPAN = (5188105048, 6917055743)
DONOR_COLUMNS = ("donor", "Donor ID", "donor_id", "donor_label")
ENSEMBL_PREFIX = "ENSG"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_str_array(values) -> np.ndarray:
    series = pd.Series(values, copy=False).astype("string")
    if series.isna().any():
        raise ValueError("Missing identifiers are not allowed.")
    return series.astype(str).to_numpy()


def _matrix_values(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.data
    return np.asarray(matrix).ravel()


def assert_raw_counts(matrix) -> None:
    if not sparse.issparse(matrix):
        raise ValueError("Query matrix must be sparse raw counts.")
    values = _matrix_values(matrix)
    if values.size == 0:
        return
    if not np.isfinite(values).all():
        raise ValueError("Query matrix contains non-finite values.")
    if np.min(values) < 0:
        raise ValueError("Query matrix contains negative values.")
    if not np.allclose(values, np.round(values)):
        raise ValueError("Query matrix must contain integer raw counts.")


@contextmanager
def staging_path(destination: Path):
    """Reserve a private path on the destination filesystem for atomic promotion."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False
    ) as handle:
        stage = Path(handle.name)
    try:
        yield stage
    finally:
        stage.unlink(missing_ok=True)


def download_pinned_file(url: str, dest: Path, expected_bytes: int | None = None) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        return dest
    request = urllib.request.Request(url, headers={"User-Agent": "mapmycells-predict/0.1"})
    with staging_path(dest) as tmp:
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as handle:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                handle.write(chunk)
        downloaded_bytes = tmp.stat().st_size
        if expected_bytes is not None and downloaded_bytes != expected_bytes:
            raise ValueError(
                f"Downloaded {dest.name} has {downloaded_bytes} bytes; expected {expected_bytes}."
            )
        tmp.replace(dest)
    return dest


def stats_file_is_complete(path: Path, expected_bytes: int | None = None) -> bool:
    path = Path(path)
    if expected_bytes is None:
        expected_bytes = STATS_BYTES
    return path.is_file() and path.stat().st_size == expected_bytes


def extract_mapping_stats(src_path: Path, dst_path: Path) -> Path:
    """Copy only the datasets required for mapping with a precomputed marker lookup."""
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    with staging_path(dst_path) as tmp:
        with h5py.File(src_path, "r") as src, h5py.File(tmp, "w") as dst:
            missing = [key for key in MAPPING_STATS_DATASETS if key not in src]
            if missing:
                raise ValueError(f"Reference stats file is missing datasets: {missing}")
            for key in MAPPING_STATS_DATASETS:
                src.copy(key, dst)
            dst.attrs["source_path"] = str(src_path)
            dst.attrs["source_version_id"] = STATS_VERSION_ID
            dst.attrs["mapping_datasets"] = json.dumps(list(MAPPING_STATS_DATASETS))
            dst.attrs["source_release"] = STATS_RELEASE
            dst.attrs["source_matrices"] = json.dumps(list(STATS_SOURCE_MATRICES))
        audit_mapping_stats(tmp)
        tmp.replace(dst_path)
    return dst_path


def mapping_stats_are_valid(path: Path) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as handle:
            if not all(key in handle for key in MAPPING_STATS_DATASETS):
                return False
            if handle["sum"].ndim != 2 or handle["n_cells"].ndim != 1:
                return False
            if handle["sum"].shape[0] != handle["n_cells"].shape[0]:
                return False
        return True
    except OSError:
        return False


def s3_read_range(url: str, start: int, end_inclusive: int, timeout: int = 300) -> bytes:
    if start < 0 or end_inclusive < start:
        raise ValueError(f"Invalid byte range {start}-{end_inclusive}")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "mapmycells-predict/0.1",
            "Range": f"bytes={start}-{end_inclusive}",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    expected = end_inclusive - start + 1
    if len(payload) != expected:
        raise ValueError(
            f"S3 range {start}-{end_inclusive} returned {len(payload)} bytes; expected {expected}."
        )
    return payload


class RangeReader:
    """Seekable file-like reader over HTTP or local byte ranges for h5py.File."""

    def __init__(self, size: int, read_range, block_size: int = 1 << 20):
        self.size = int(size)
        self._read_range = read_range
        self.block_size = int(block_size)
        self.pos = 0
        self._cache: dict[int, bytes] = {}
        self.n_requests = 0
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence {whence}")
        if self.pos < 0:
            raise ValueError("Negative seek position")
        return self.pos

    def _block(self, index: int) -> bytes:
        cached = self._cache.get(index)
        if cached is not None:
            return cached
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        payload = self._read_range(start, end)
        self._cache[index] = payload
        self.n_requests += 1
        self.bytes_fetched += len(payload)
        return payload

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(int(n), self.size - self.pos))
        out = bytearray()
        while n:
            block_index = self.pos // self.block_size
            block = self._block(block_index)
            inner = self.pos - block_index * self.block_size
            take = min(n, len(block) - inner)
            if take <= 0:
                break
            out += block[inner : inner + take]
            self.pos += take
            n -= take
        return bytes(out)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def open_s3_range_reader(url: str = STATS_URL, size: int = STATS_BYTES) -> RangeReader:
    return RangeReader(size, lambda start, end: s3_read_range(url, start, end))


def _decode_h5_bytes(value) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    return bytes(value)


def inspect_remote_mapping_stats(url: str = STATS_URL) -> dict:
    reader = open_s3_range_reader(url)
    with h5py.File(reader, "r") as handle:
        missing = [name for name in MAPPING_STATS_DATASETS if name not in handle]
        if missing:
            raise ValueError(f"Pinned stats object is missing datasets: {missing}")
        sum_ds = handle["sum"]
        if sum_ds.compression is not None:
            raise ValueError(f"sum dataset is compressed with {sum_ds.compression}; expected uncompressed.")
        chunks = []
        for index in range(sum_ds.id.get_num_chunks()):
            info = sum_ds.id.get_chunk_info(index)
            if info.filter_mask != 0:
                raise ValueError(f"sum chunk {index} has filter_mask {info.filter_mask}.")
            chunks.append(
                {
                    "index": index,
                    "offset": tuple(int(v) for v in info.chunk_offset),
                    "byte_offset": int(info.byte_offset),
                    "size": int(info.size),
                }
            )
        metadata = json.loads(_decode_h5_bytes(handle["metadata"][()]).decode("utf-8"))
        source_paths = [str(path) for path in metadata.get("config", {}).get("h5ad_path_list", [])]
        if not any("WHB-10Xv3/20240330" in path for path in source_paths):
            raise ValueError("Pinned stats metadata does not reference WHB-10Xv3/20240330 matrices.")
        report = {
            "url": url,
            "version_id": STATS_VERSION_ID,
            "release": STATS_RELEASE,
            "keys": list(handle.keys()),
            "sum_shape": list(sum_ds.shape),
            "sum_dtype": str(sum_ds.dtype),
            "sum_chunks": list(sum_ds.chunks) if sum_ds.chunks is not None else None,
            "sum_compression": sum_ds.compression,
            "n_cells_shape": list(handle["n_cells"].shape),
            "n_chunks": len(chunks),
            "chunks": chunks,
            "source_matrices": source_paths,
            "header_requests": reader.n_requests,
            "header_bytes": reader.bytes_fetched,
        }
    if tuple(report["sum_shape"]) != EXPECTED_SUM_SHAPE:
        raise ValueError(f"Unexpected sum shape {report['sum_shape']}; expected {EXPECTED_SUM_SHAPE}.")
    if tuple(report["sum_chunks"] or ()) != EXPECTED_SUM_CHUNKS:
        raise ValueError(f"Unexpected sum chunks {report['sum_chunks']}; expected {EXPECTED_SUM_CHUNKS}.")
    if report["n_chunks"] != EXPECTED_SUM_N_CHUNKS:
        raise ValueError(f"Unexpected sum chunk count {report['n_chunks']}.")
    sizes = {chunk["size"] for chunk in chunks}
    if sizes != {EXPECTED_SUM_CHUNK_BYTES}:
        raise ValueError(f"Unexpected sum chunk sizes {sorted(sizes)}.")
    span = (
        min(chunk["byte_offset"] for chunk in chunks),
        max(chunk["byte_offset"] + chunk["size"] - 1 for chunk in chunks),
    )
    if span != EXPECTED_SUM_SPAN:
        raise ValueError(f"Unexpected sum byte span {span}; expected {EXPECTED_SUM_SPAN}.")
    report["sum_span"] = list(span)
    report["sum_bytes"] = sum(chunk["size"] for chunk in chunks)
    return report


def fetch_mapping_stats_from_s3(
    dst_path: Path,
    url: str = STATS_URL,
    n_workers: int = 4,
) -> Path:
    """Build a mapping-only stats file from the six required HDF5 datasets."""
    dst_path = Path(dst_path)
    print(f"Opening pinned MapMyCells stats via S3 ranges: {url}", flush=True)
    remote = inspect_remote_mapping_stats(url)
    print(
        "Selective transfer starting: "
        f"{remote['n_chunks']} uncompressed sum chunks, {remote['sum_bytes']} bytes, "
        f"span {remote['sum_span'][0]}..{remote['sum_span'][1]}",
        flush=True,
    )

    reader = open_s3_range_reader(url)
    with h5py.File(reader, "r") as src:
        small = {
            name: src[name][()]
            for name in ("metadata", "cluster_to_row", "col_names", "taxonomy_tree", "n_cells")
        }

    def _download_chunk(chunk: dict) -> tuple[dict, bytes]:
        start = chunk["byte_offset"]
        end = start + chunk["size"] - 1
        payload = s3_read_range(url, start, end, timeout=600)
        digest = hashlib.sha256(payload).hexdigest()
        chunk = dict(chunk)
        chunk["sha256"] = digest
        return chunk, payload

    downloaded = []
    with staging_path(dst_path) as tmp:
        with h5py.File(tmp, "w") as dst:
            for name in ("metadata", "cluster_to_row", "col_names", "taxonomy_tree"):
                dst.create_dataset(name, data=small[name])
            dst.create_dataset("n_cells", data=np.asarray(small["n_cells"]))
            sum_ds = dst.create_dataset(
                "sum",
                shape=EXPECTED_SUM_SHAPE,
                dtype="<f8",
                chunks=EXPECTED_SUM_CHUNKS,
            )
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_download_chunk, chunk) for chunk in remote["chunks"]]
                for future in as_completed(futures):
                    chunk, payload = future.result()
                    sum_ds.id.write_direct_chunk(chunk["offset"], payload)
                    downloaded.append(chunk)
                    print(
                        f"Fetched sum chunk {chunk['index']+1}/{remote['n_chunks']} "
                        f"offset={chunk['offset']} bytes={chunk['size']}",
                        flush=True,
                    )
            dst.attrs["source_url"] = url
            dst.attrs["source_version_id"] = STATS_VERSION_ID
            dst.attrs["source_release"] = STATS_RELEASE
            dst.attrs["source_matrices"] = json.dumps(remote["source_matrices"])
            dst.attrs["mapping_datasets"] = json.dumps(list(MAPPING_STATS_DATASETS))
            dst.attrs["fetch"] = "s3-byte-ranges"
            dst.attrs["sum_chunk_sha256"] = json.dumps(
                {str(item["index"]): item["sha256"] for item in sorted(downloaded, key=lambda row: row["index"])}
            )
        audit_mapping_stats(tmp, remote, require_reference_shape=True)
        tmp.replace(dst_path)
    return dst_path


def audit_mapping_stats(
    path: Path,
    remote: dict | None = None,
    require_reference_shape: bool = False,
) -> dict:
    path = Path(path)
    with h5py.File(path, "r") as handle:
        if not mapping_stats_are_valid(path):
            raise RuntimeError(f"Compact mapping stats failed validation: {path}")
        metadata = json.loads(_decode_h5_bytes(handle["metadata"][()]).decode("utf-8"))
        source_paths = [str(item) for item in metadata.get("config", {}).get("h5ad_path_list", [])]
        if require_reference_shape:
            if not any("WHB-10Xv3/20240330" in item for item in source_paths):
                raise ValueError("Compact stats metadata does not reference WHB-10Xv3/20240330 matrices.")
            sum_ds = handle["sum"]
            if sum_ds.shape != EXPECTED_SUM_SHAPE:
                raise ValueError(f"Compact sum shape {sum_ds.shape} != {EXPECTED_SUM_SHAPE}")
            if sum_ds.dtype != np.dtype("<f8") or sum_ds.chunks != EXPECTED_SUM_CHUNKS:
                raise ValueError("Compact sum has an unexpected dtype or chunk layout.")
            staged_offsets = {
                info.chunk_offset
                for info in (sum_ds.id.get_chunk_info(i) for i in range(sum_ds.id.get_num_chunks()))
            }
            if remote is not None and staged_offsets != {chunk["offset"] for chunk in remote["chunks"]}:
                raise ValueError("Compact sum is missing expected chunks or contains unexpected chunks.")
            for name, expected_type in (("cluster_to_row", dict), ("col_names", list), ("taxonomy_tree", dict)):
                value = json.loads(_decode_h5_bytes(handle[name][()]).decode("utf-8"))
                if not isinstance(value, expected_type):
                    raise ValueError(f"Compact {name} has an unexpected structure.")
                if name == "col_names" and len(value) != sum_ds.shape[1]:
                    raise ValueError("Compact gene identifiers do not match the sum columns.")
        if handle["sum"].compression is not None:
            raise ValueError("Compact sum dataset must remain uncompressed.")
        sample = np.asarray(handle["sum"][0, : min(8, handle["sum"].shape[1])], dtype=np.float64)
        if sample.size and not np.isfinite(sample).all():
            raise ValueError("Compact sum matrix contains non-finite values.")
        report = {
            "path": str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "sum_shape": list(handle["sum"].shape),
            "n_cells": int(handle["n_cells"].shape[0]),
            "source_matrices": source_paths,
            "datasets": list(MAPPING_STATS_DATASETS),
        }
    if remote is not None:
        report["remote"] = {
            "version_id": remote["version_id"],
            "sum_span": remote["sum_span"],
            "sum_bytes": remote["sum_bytes"],
            "n_chunks": remote["n_chunks"],
            "compression": remote["sum_compression"],
        }
    return report


def ensure_mapping_stats(
    stats_path: Path,
    mapping_stats_path: Path,
) -> Path:
    mapping_stats_path = Path(mapping_stats_path)
    if mapping_stats_are_valid(mapping_stats_path):
        try:
            audit_mapping_stats(mapping_stats_path, require_reference_shape=False)
            return mapping_stats_path
        except (OSError, ValueError, RuntimeError):
            pass
    stats_path = Path(stats_path)
    if stats_file_is_complete(stats_path):
        try:
            with h5py.File(stats_path, "r") as handle:
                if all(key in handle for key in ("taxonomy_tree", "col_names", "sum")):
                    return extract_mapping_stats(stats_path, mapping_stats_path)
        except OSError:
            pass
    # Incomplete local archives are ignored. Default path is pinned S3 range fetch.
    return fetch_mapping_stats_from_s3(mapping_stats_path)


def load_donor_roster(path: Path) -> set[str]:
    frame = pd.read_csv(path)
    if "donor_label" not in frame.columns:
        raise ValueError(f"{path} is missing donor_label.")
    labels = {str(value) for value in frame["donor_label"].tolist()}
    if not labels:
        raise ValueError(f"{path} contains no donor labels.")
    return labels


def compare_reference_and_query_rosters(whb_donors: set[str], sea_donors: set[str]) -> dict:
    overlap = sorted(whb_donors & sea_donors)
    report = {
        "n_whb_donors": len(whb_donors),
        "n_sea_donors": len(sea_donors),
        "whb_donors": sorted(whb_donors),
        "sea_donors": sorted(sea_donors),
        "intersection": overlap,
        "disjoint": not overlap,
    }
    if len(whb_donors) != EXPECTED_WHB_DONORS:
        raise ValueError(
            f"WHB roster has {len(whb_donors)} donors; expected {EXPECTED_WHB_DONORS}."
        )
    if len(sea_donors) != EXPECTED_SEA_DONORS:
        raise ValueError(
            f"SEA-AD roster has {len(sea_donors)} donors; expected {EXPECTED_SEA_DONORS}."
        )
    if overlap:
        raise ValueError(f"WHB and SEA-AD donor rosters intersect: {overlap}")
    return report


def donor_ids_from_adata(adata: ad.AnnData) -> list[str]:
    for column in DONOR_COLUMNS:
        if column in adata.obs:
            values = _as_str_array(adata.obs[column])
            return sorted(set(values.tolist()))
    raise ValueError(
        "Bounded AnnData must include a donor column for roster validation "
        f"(tried {list(DONOR_COLUMNS)})."
    )


def validate_query_donors(query_donors: list[str], sea_donors: set[str], whb_donors: set[str]) -> None:
    missing = [donor for donor in query_donors if donor not in sea_donors]
    if missing:
        raise ValueError(f"Bounded donor IDs missing from the SEA-AD roster: {missing}")
    leaked = [donor for donor in query_donors if donor in whb_donors]
    if leaked:
        raise ValueError(f"Bounded donor IDs overlap the WHB reference roster: {leaked}")


def gene_identifiers(adata: ad.AnnData) -> np.ndarray:
    if "gene_ids" in adata.var.columns:
        genes = _as_str_array(adata.var["gene_ids"])
    else:
        genes = _as_str_array(adata.var_names)
    if not all(gene.startswith(ENSEMBL_PREFIX) for gene in genes):
        raise ValueError(
            "MapMyCells WHB mapping requires Ensembl gene IDs in var['gene_ids'] "
            "or as var_names."
        )
    if len(set(genes.tolist())) != len(genes):
        raise ValueError("Ensembl gene IDs must be unique.")
    return genes


def build_query_anndata(adata: ad.AnnData) -> ad.AnnData:
    """Return a mapper query with raw counts and identifiers only."""
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("Query AnnData must contain cells and genes.")
    matrix = adata.X
    if not sparse.issparse(matrix):
        raise ValueError("Query matrix must be sparse raw counts.")
    matrix = sparse.csr_matrix(matrix)
    matrix.sort_indices()
    assert_raw_counts(matrix)
    cell_ids = pd.Index(_as_str_array(adata.obs_names), name="cell_id")
    if not cell_ids.is_unique:
        raise ValueError("Cell IDs must be unique.")
    genes = pd.Index(gene_identifiers(adata), name="gene_id")
    query = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=cell_ids),
        var=pd.DataFrame(index=genes),
    )
    if list(query.obs.columns):
        raise RuntimeError("Query obs must not retain SEA-AD metadata columns.")
    return query


def write_query_h5ad(query: ad.AnnData, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    query.write_h5ad(path)
    return path


def _require_mapper():
    try:
        import cell_type_mapper
        from cell_type_mapper.cli.from_specified_markers import FromSpecifiedMarkersRunner
    except ImportError as exc:
        raise ImportError(
            "cell_type_mapper v1.7.5 is required. Install the mapmycells extra "
            "and setuptools (marshmallow 3.12.2 needs the distutils shim on Python 3.12)."
        ) from exc
    version = getattr(cell_type_mapper, "__version__", None)
    if version != MAPPER_VERSION:
        raise RuntimeError(f"Expected cell_type_mapper {MAPPER_VERSION}, found {version}.")
    return FromSpecifiedMarkersRunner


def mapper_config(
    query_path: Path,
    stats_path: Path,
    markers_path: Path,
    extended_path: Path,
    csv_path: Path,
    log_path: Path,
    tmp_dir: Path,
    n_processors: int = N_PROCESSORS,
) -> dict:
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return {
        "query_path": str(query_path),
        "extended_result_path": str(extended_path),
        "csv_result_path": str(csv_path),
        "log_path": str(log_path),
        "tmp_dir": str(tmp_dir),
        "cloud_safe": False,
        "flatten": False,
        "verbose_stdout": True,
        "query_markers": {
            "serialized_lookup": str(markers_path),
            "collapse_markers": False,
        },
        "precomputed_stats": {"path": str(stats_path)},
        "type_assignment": {
            "normalization": NORMALIZATION,
            "bootstrap_factor": BOOTSTRAP_FACTOR,
            "bootstrap_iteration": BOOTSTRAP_ITERATIONS,
            "n_processors": int(n_processors),
            "rng_seed": RNG_SEED,
            "algorithm": "hierarchical",
        },
    }


def run_mapper(config: dict) -> None:
    runner_cls = _require_mapper()
    runner = runner_cls(args=[], input_data=config)
    runner.run()


def _level_payload(record: dict, readable: str, machine: str) -> dict:
    payload = record.get(machine) or record.get(readable)
    if not isinstance(payload, dict):
        raise ValueError(f"Mapping result is missing taxonomy level {readable}/{machine}.")
    return payload


def assignments_from_extended_json(path: Path, taxonomy_tree: dict | None = None) -> pd.DataFrame:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    results = payload["results"]
    tree = taxonomy_tree or payload.get("taxonomy_tree") or {}
    rows = []
    for record in results:
        row = {"cell_id": str(record["cell_id"])}
        for readable, machine in TAXONOMY_LEVELS:
            level = _level_payload(record, readable, machine)
            label = str(level["assignment"])
            name = taxonomy_node_name(tree, machine, label)
            row[readable] = name
            row[f"{readable}_label"] = label
            row[f"{readable}_name"] = name
            probability = level.get("bootstrapping_probability")
            row[f"{readable}_bootstrapping_probability"] = (
                None if probability is None else float(probability)
            )
        rows.append(row)
    frame = pd.DataFrame(rows, columns=list(ASSIGNMENT_COLUMNS))
    if frame["cell_id"].duplicated().any():
        raise ValueError("Mapper returned duplicate cell IDs.")
    return frame.sort_values("cell_id", kind="mergesort").reset_index(drop=True)


def taxonomy_node_name(tree: dict, level: str, label: str) -> str:
    """Resolve a MapMyCells machine label to the taxonomy's readable name."""
    if not tree:
        return label
    name_map = tree.get("name_mapper") or {}
    level_map = name_map.get(level) if isinstance(name_map, dict) else None
    if isinstance(level_map, dict) and label in level_map:
        payload = level_map[label]
        if isinstance(payload, dict) and payload.get("name"):
            return str(payload["name"])
        if isinstance(payload, str):
            return payload
    if isinstance(name_map, dict) and label in name_map:
        payload = name_map[label]
        if isinstance(payload, dict) and payload.get("name"):
            return str(payload["name"])
        if isinstance(payload, str):
            return payload
    return label


def parse_mapper_csv(path: Path) -> pd.DataFrame:
    with Path(path).open(encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    from io import StringIO

    frame = pd.read_csv(StringIO("".join(lines)))
    rename = {}
    if "cell_id" not in frame.columns:
        rename[frame.columns[0]] = "cell_id"
        frame = frame.rename(columns=rename)
    rows = []
    for record in frame.to_dict(orient="records"):
        row = {"cell_id": str(record["cell_id"])}
        for readable, _machine in TAXONOMY_LEVELS:
            label = record.get(f"{readable}_label")
            name = record.get(f"{readable}_name", label)
            if label is None or (isinstance(label, float) and np.isnan(label)):
                raise ValueError(f"Mapper CSV is missing {readable}_label.")
            row[readable] = str(name)
            row[f"{readable}_label"] = str(label)
            row[f"{readable}_name"] = str(name)
            probability = record.get(f"{readable}_bootstrapping_probability")
            row[f"{readable}_bootstrapping_probability"] = (
                None if probability is None or probability == "" else float(probability)
            )
        rows.append(row)
    out = pd.DataFrame(rows, columns=list(ASSIGNMENT_COLUMNS))
    return out.sort_values("cell_id", kind="mergesort").reset_index(drop=True)


def write_run_audit(
    path: Path,
    roster: dict,
    query_donors: list[str],
    mapping_stats: Path,
    n_processors: int,
    query_path: Path,
    assignments_path: Path | None,
) -> Path:
    payload = {
        "mapper": {
            "package": "cell_type_mapper",
            "version": MAPPER_VERSION,
            "commit": MAPPER_COMMIT,
            "taxonomy": TAXONOMY_ID,
            "normalization": NORMALIZATION,
            "bootstrap_factor": BOOTSTRAP_FACTOR,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "rng_seed": RNG_SEED,
            "n_processors": int(n_processors),
            "markers_version_id": MARKERS_VERSION_ID,
            "stats_version_id": STATS_VERSION_ID,
            "stats_release": STATS_RELEASE,
        },
        "donors": {
            "whb_version_id": WHB_DONOR_VERSION_ID,
            "sea_version_id": SEA_DONOR_VERSION_ID,
            "n_whb_donors": roster["n_whb_donors"],
            "n_sea_donors": roster["n_sea_donors"],
            "whb_donors": roster["whb_donors"],
            "intersection": roster["intersection"],
            "query_donors": query_donors,
            "query_donors_in_sea_roster": True,
        },
        "mapping_stats": audit_mapping_stats(mapping_stats, require_reference_shape=False),
        "bounded_sha256": sha256_file(query_path),
        "assignments_sha256": (
            None if assignments_path is None else sha256_file(assignments_path)
        ),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_assignments(frame: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    missing = [column for column in ("cell_id", "cluster", "supercluster") if column not in frame]
    if missing:
        raise ValueError(f"assignments table is missing columns: {missing}")
    ordered = frame.loc[:, [column for column in ASSIGNMENT_COLUMNS if column in frame.columns]]
    ordered.to_csv(path, index=False)
    return path


def ensure_small_reference_files(
    markers_path: Path = DEFAULT_MARKERS_PATH,
    whb_donor_path: Path = DEFAULT_WHB_DONOR_PATH,
    sea_donor_path: Path = DEFAULT_SEA_DONOR_PATH,
) -> None:
    download_pinned_file(MARKERS_URL, markers_path, expected_bytes=MARKERS_BYTES)
    download_pinned_file(WHB_DONOR_URL, whb_donor_path, expected_bytes=WHB_DONOR_BYTES)
    download_pinned_file(SEA_DONOR_URL, sea_donor_path, expected_bytes=SEA_DONOR_BYTES)


def run_prediction(
    query_path: Path = DEFAULT_QUERY_PATH,
    assignments_path: Path = DEFAULT_ASSIGNMENTS_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    mapping_stats_path: Path = DEFAULT_MAPPING_STATS_PATH,
    markers_path: Path = DEFAULT_MARKERS_PATH,
    whb_donor_path: Path = DEFAULT_WHB_DONOR_PATH,
    sea_donor_path: Path = DEFAULT_SEA_DONOR_PATH,
    query_h5ad_path: Path = DEFAULT_QUERY_H5AD_PATH,
    extended_path: Path = DEFAULT_EXTENDED_PATH,
    mapper_csv_path: Path = DEFAULT_MAPPER_CSV_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    tmp_dir: Path = DEFAULT_TMP_DIR,
    audit_path: Path = DEFAULT_AUDIT_PATH,
    n_processors: int = N_PROCESSORS,
    skip_mapping: bool = False,
) -> pd.DataFrame:
    query_path = Path(query_path)
    if not query_path.is_file():
        raise FileNotFoundError(f"Bounded query not found: {query_path}")

    ensure_small_reference_files(markers_path, whb_donor_path, sea_donor_path)
    mapping_stats = ensure_mapping_stats(
        stats_path,
        mapping_stats_path,
    )

    adata = ad.read_h5ad(query_path)
    query_donors = donor_ids_from_adata(adata)
    roster = compare_reference_and_query_rosters(
        load_donor_roster(whb_donor_path),
        load_donor_roster(sea_donor_path),
    )
    validate_query_donors(query_donors, set(roster["sea_donors"]), set(roster["whb_donors"]))
    query = build_query_anndata(adata)
    write_query_h5ad(query, query_h5ad_path)

    if skip_mapping:
        write_run_audit(audit_path, roster, query_donors, mapping_stats, n_processors, query_path, None)
        return pd.DataFrame(columns=list(ASSIGNMENT_COLUMNS))

    config = mapper_config(
        query_h5ad_path,
        mapping_stats,
        markers_path,
        extended_path,
        mapper_csv_path,
        log_path,
        tmp_dir,
        n_processors=n_processors,
    )
    run_mapper(config)
    if Path(extended_path).is_file():
        assignments = assignments_from_extended_json(extended_path)
    else:
        assignments = parse_mapper_csv(mapper_csv_path)
    expected_ids = set(query.obs_names.astype(str))
    observed_ids = set(assignments["cell_id"].astype(str))
    if observed_ids != expected_ids:
        missing = sorted(expected_ids - observed_ids)
        extra = sorted(observed_ids - expected_ids)
        raise ValueError(
            f"Assignment cell IDs do not match the query. missing={missing[:5]} extra={extra[:5]}"
        )
    write_assignments(assignments, assignments_path)
    write_run_audit(
        audit_path, roster, query_donors, mapping_stats, n_processors, query_path, assignments_path
    )
    return assignments


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, default=DEFAULT_QUERY_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_ASSIGNMENTS_PATH)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--markers", type=Path, default=DEFAULT_MARKERS_PATH)
    parser.add_argument("--n-processors", type=int, default=N_PROCESSORS)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate rosters and write the identifier-only query without mapping.",
    )
    parser.add_argument(
        "--fetch-mapping-stats-only",
        action="store_true",
        help="Fetch the six mapping datasets by S3 byte range and exit.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    if args.fetch_mapping_stats_only:
        ensure_small_reference_files(args.markers, DEFAULT_WHB_DONOR_PATH, DEFAULT_SEA_DONOR_PATH)
        path = ensure_mapping_stats(args.stats, DEFAULT_MAPPING_STATS_PATH)
        print(path)
        return
    run_prediction(
        query_path=args.query,
        assignments_path=args.output,
        stats_path=args.stats,
        markers_path=args.markers,
        n_processors=args.n_processors,
        skip_mapping=args.prepare_only,
    )


if __name__ == "__main__":
    main()
