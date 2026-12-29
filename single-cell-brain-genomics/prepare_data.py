#!/usr/bin/env python3
"""Download and bound public SEA-AD MTG and DLPFC snRNA-seq nuclei.

Writes data/bounded.h5ad with sparse raw UMI counts and obs columns donor,
region, and label. Donor objects are opened in backed mode, subset immediately
with a fixed cap per donor/region/subclass, and released before the next file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BOUNDED_PATH = DATA_DIR / "bounded.h5ad"
PROVENANCE_PATH = DATA_DIR / "provenance.json"
DONOR_CSV = DATA_DIR / "mapmycells" / "donor.SEA-AD-Multiregion-10X.20260801.csv"

S3_BUCKET = "sea-ad-single-cell-profiling"
S3_HTTPS = f"https://{S3_BUCKET}.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
RELEASE = "2026-06-22"
N_DONORS = 8
MIN_DONORS = 5
SUBCLASS_CAP = 40
LABEL_FIELD = "Subclass"
DOWNLOAD_WORKERS = 4
USER_AGENT = "single-cell-brain-genomics-prepare-data/0.1"

DONOR_CSV_URL = (
    "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/"
    "metadata/SEA-AD-Multiregion-10X/20260801/donor.csv"
    "?versionId=0aKRdb6sqyzUKTGN0SlWKOkVbWt0xcol"
)
DONOR_CSV_VERSION_ID = "0aKRdb6sqyzUKTGN0SlWKOkVbWt0xcol"
DONOR_CSV_SHA256 = "47d17b539675506cbadf9746c55632c8db284941d8a0d2fb9fc67a75c863def7"
WORKBOOK_PATH = RAW_DIR / "sea-ad_cohort_donor_metadata_072524.xlsx"
WORKBOOK_URL = (
    "https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/"
    "68debdfdd1b8e9f8fd64dab0_sea-ad_cohort_donor_metadata_072524.xlsx"
)
XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

REGIONS = (
    {
        "region": "MTG",
        "native_region": "MTG",
        "folder": "MTG",
        "file_token": "MTG",
        "anatomy": "middle temporal gyrus",
    },
    {
        "region": "DLPFC",
        "native_region": "DFC",
        "folder": "PFC",
        "file_token": "DFC",
        "anatomy": "dorsolateral prefrontal cortex / DFC / A9 / PFC",
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def http_request(url: str, timeout: int = 120):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=timeout, context=ssl.create_default_context())


def download_file(
    url: str,
    dest: Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    *,
    cache_only: bool = False,
) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size is None or dest.stat().st_size == expected_size):
        cached_digest = sha256_file(dest)
        if expected_sha256 is None or cached_digest == expected_sha256:
            return {
                "url": url,
                "path": str(dest.relative_to(PROJECT_ROOT)),
                "bytes": dest.stat().st_size,
                "sha256": cached_digest,
                "reused_existing": True,
            }
    if cache_only:
        raise ValueError(f"Missing, incomplete, or invalid cached object: {dest}")

    digest = hashlib.sha256()
    downloaded_size = 0
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent, prefix=f".{dest.name}.", suffix=".part", delete=False
        ) as handle:
            tmp = Path(handle.name)
            with http_request(url, timeout=600) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(chunk)
                    digest.update(chunk)
                    downloaded_size += len(chunk)
        if expected_size is not None and downloaded_size != expected_size:
            raise RuntimeError(
                f"Downloaded size mismatch for {url}: {downloaded_size} != {expected_size}"
            )
        downloaded_digest = digest.hexdigest()
        if expected_sha256 is not None and downloaded_digest != expected_sha256:
            raise ValueError(f"SHA-256 differs from the recorded source for {dest.name}.")
        tmp.replace(dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return {
        "url": url,
        "path": str(dest.relative_to(PROJECT_ROOT)),
        "bytes": dest.stat().st_size,
        "sha256": downloaded_digest,
        "reused_existing": False,
    }


def list_s3(prefix: str) -> list[dict]:
    token = None
    contents: list[dict] = []
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        url = f"{S3_HTTPS}/?{urllib.parse.urlencode(query)}"
        with http_request(url) as response:
            root = ET.fromstring(response.read())
        for item in root.findall("s3:Contents", S3_NS):
            contents.append(
                {
                    "key": item.find("s3:Key", S3_NS).text,
                    "size": int(item.find("s3:Size", S3_NS).text),
                    "etag": item.find("s3:ETag", S3_NS).text.strip('"'),
                    "last_modified": item.find("s3:LastModified", S3_NS).text,
                }
            )
        truncated = root.find("s3:IsTruncated", S3_NS)
        if truncated is None or truncated.text != "true":
            break
        token = root.find("s3:NextContinuationToken", S3_NS).text
    return contents


def donor_object_name(region_info: dict, donor: str) -> str:
    return f"{donor}_SEAAD_{region_info['file_token']}_RNAseq_final-nuclei.{RELEASE}.h5ad"


def _as_str(values) -> np.ndarray:
    series = pd.Series(values, copy=False).astype("string")
    if series.isna().any():
        raise ValueError("Missing values in required annotations.")
    return series.astype(str).to_numpy()


def _normalize_meta_value(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def load_donor_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        download_file(DONOR_CSV_URL, path, expected_sha256=DONOR_CSV_SHA256)
    digest = sha256_file(path)
    if digest != DONOR_CSV_SHA256:
        raise ValueError(
            f"Donor CSV checksum {digest} does not match pinned version {DONOR_CSV_VERSION_ID}."
        )
    frame = pd.read_csv(path)
    if "donor_label" not in frame.columns:
        raise ValueError("Pinned donor CSV is missing donor_label.")
    if frame["donor_label"].duplicated().any():
        raise ValueError("Pinned donor CSV contains duplicate donor_label values.")
    return frame.set_index("donor_label", drop=False)


def choose_row_indices(obs: pd.DataFrame, cap: int) -> np.ndarray:
    labels = _as_str(obs[LABEL_FIELD])
    cell_ids = _as_str(obs.index)
    used = None
    if "Used in analysis" in obs.columns:
        used = pd.Series(obs["Used in analysis"]).astype(bool).to_numpy()
    selected: list[int] = []
    for label in sorted(set(labels)):
        mask = labels == label
        if used is not None:
            mask &= used
        positions = np.flatnonzero(mask)
        order = np.argsort(cell_ids[positions], kind="mergesort")
        selected.extend(positions[order][:cap].tolist())
    return np.asarray(sorted(selected), dtype=int)


def basename_donor_id(path: Path) -> str:
    name = path.name
    if "_SEAAD_" not in name:
        raise ValueError(f"{name} does not contain the expected SEA-AD donor basename.")
    return name.split("_SEAAD_")[0]


def subset_donor_object(path: Path, region_info: dict, donor: str, cap: int) -> tuple[ad.AnnData, dict]:
    basename_donor = basename_donor_id(path)
    if basename_donor != donor:
        raise ValueError(f"{path.name} basename donor {basename_donor} != {donor}")
    backed = ad.read_h5ad(path, backed="r")
    try:
        obs = backed.obs
        donors = set(_as_str(obs["Donor ID"]))
        native_regions = set(_as_str(obs["Brain Region"]))
        if donors != {donor}:
            raise ValueError(f"{path.name} donor IDs {sorted(donors)} != {donor}")
        if native_regions != {region_info["native_region"]}:
            raise ValueError(
                f"{path.name} Brain Region {sorted(native_regions)} != {region_info['native_region']}"
            )
        row_idx = choose_row_indices(obs, cap)
        if row_idx.size == 0:
            raise ValueError(f"{path.name} retained no nuclei after the subclass cap.")
        memory = backed[row_idx].to_memory()
        source_n = int(backed.n_obs)
        source_labels = sorted(set(_as_str(obs[LABEL_FIELD])))
        sex = _as_str(obs["Sex"])[0] if "Sex" in obs.columns else ""
        gender = _as_str(obs["Gender"])[0] if "Gender" in obs.columns else ""
        age = _as_str(obs["Age at Death"])[0] if "Age at Death" in obs.columns else ""
        severely_affected = (
            _as_str(obs["Severely Affected Donor"])[0]
            if "Severely Affected Donor" in obs.columns
            else ""
        )
    finally:
        if getattr(backed, "file", None) is not None:
            backed.file.close()

    if "UMIs" not in memory.layers:
        raise ValueError(f"{path.name} is missing layers['UMIs'] raw counts.")
    counts = memory.layers["UMIs"]
    counts = counts.tocsr() if sparse.issparse(counts) else sparse.csr_matrix(counts)
    values = counts.data
    if values.size and (
        not np.isfinite(values).all()
        or np.min(values) < 0
        or not np.allclose(values, np.round(values))
    ):
        raise ValueError(f"{path.name} UMIs are not non-negative integer raw counts.")
    counts = counts.astype(np.int32)
    counts.eliminate_zeros()

    source_ids = _as_str(memory.obs_names)
    var_names = pd.Index(_as_str(memory.var_names), name="gene")
    if not var_names.is_unique:
        raise ValueError(f"{path.name} has non-unique gene names.")
    var = pd.DataFrame(index=var_names)
    if "gene_ids" in memory.var:
        var["gene_ids"] = _as_str(memory.var["gene_ids"])

    bounded = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {
                "donor": np.repeat(donor, memory.n_obs),
                "region": np.repeat(region_info["region"], memory.n_obs),
                "label": _as_str(memory.obs[LABEL_FIELD]),
            },
            index=pd.Index(
                [f"{region_info['region']}:{cell_id}" for cell_id in source_ids],
                name="cell_id",
            ),
        ),
        var=var,
    )
    info = {
        "donor": donor,
        "region": region_info["region"],
        "native_region": region_info["native_region"],
        "n_source_nuclei": source_n,
        "n_retained_nuclei": int(bounded.n_obs),
        "source_labels": source_labels,
        "retained_label_counts": {
            str(key): int(value)
            for key, value in bounded.obs["label"].value_counts().sort_index().items()
        },
        "sex": sex,
        "gender": gender,
        "age_at_death": age,
        "severely_affected": severely_affected,
        "n_genes": int(bounded.n_vars),
        "gene_ids": var["gene_ids"].tolist() if "gene_ids" in var else None,
        "gene_names": var_names.tolist(),
    }
    return bounded, info


def verify_gene_alignment(infos: list[dict]) -> dict:
    reference = infos[0]
    for other in infos[1:]:
        if other["gene_names"] != reference["gene_names"]:
            raise ValueError("Gene name order differs across donor-region objects.")
        if reference["gene_ids"] is not None and other["gene_ids"] != reference["gene_ids"]:
            raise ValueError("Ensembl gene IDs differ across donor-region objects.")
    return {
        "n_genes": len(reference["gene_names"]),
        "gene_names_unique": len(set(reference["gene_names"])) == len(reference["gene_names"]),
        "gene_ids_present": reference["gene_ids"] is not None,
        "identical_gene_order_across_inputs": True,
        "first_genes": reference["gene_names"][:5],
        "first_gene_ids": None if reference["gene_ids"] is None else reference["gene_ids"][:5],
    }


def _xlsx_colrow(cell_ref: str) -> tuple[int, int]:
    col = "".join(ch for ch in cell_ref if ch.isalpha())
    row = int("".join(ch for ch in cell_ref if ch.isdigit()))
    number = 0
    for ch in col:
        number = number * 26 + (ord(ch) - 64)
    return number - 1, row


def read_workbook_severely_affected(path: Path) -> dict[str, str]:
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", XLSX_NS):
                shared.append("".join((node.text or "") for node in item.findall(".//m:t", XLSX_NS)))
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        grid: dict[tuple[int, int], str] = {}
        max_col = 0
        max_row = 0
        for cell in sheet.findall("m:sheetData/m:row/m:c", XLSX_NS):
            col_idx, row_idx = _xlsx_colrow(cell.attrib["r"])
            value_node = cell.find("m:v", XLSX_NS)
            cell_type = cell.attrib.get("t")
            if cell_type == "s" and value_node is not None:
                value = shared[int(value_node.text)]
            elif value_node is not None:
                value = value_node.text or ""
            else:
                value = ""
            grid[(row_idx, col_idx)] = value
            max_col = max(max_col, col_idx)
            max_row = max(max_row, row_idx)
    header = [grid.get((1, idx), "") for idx in range(max_col + 1)]
    donor_idx = header.index("Donor ID")
    flag_idx = header.index("Severely Affected Donor")
    flags = {}
    for row_idx in range(2, max_row + 1):
        donor = grid.get((row_idx, donor_idx), "")
        if donor:
            flags[donor] = grid.get((row_idx, flag_idx), "")
    return flags


def verify_donor_identity(infos: list[dict], donors: pd.DataFrame, selected: list[str]) -> dict:
    missing = [donor for donor in selected if donor not in donors.index]
    if missing:
        raise ValueError(f"Selected donors missing from pinned roster: {missing}")
    identity_failures = []
    sex_vs_csv_sex = 0
    sex_matches_csv_gender = 0
    age_vs_csv = 0
    cross_region_demographic = 0
    by_donor: dict[str, list[dict]] = {}
    for info in infos:
        by_donor.setdefault(info["donor"], []).append(info)
        if info["donor"] not in donors.index:
            identity_failures.append(info["donor"])
    for donor in selected:
        pair = {item["region"]: item for item in by_donor[donor]}
        if set(pair) != {"MTG", "DLPFC"}:
            identity_failures.append(donor)
            continue
        if pair["MTG"]["native_region"] != "MTG" or pair["DLPFC"]["native_region"] != "DFC":
            identity_failures.append(donor)
        if (
            pair["MTG"]["sex"] != pair["DLPFC"]["sex"]
            or _normalize_meta_value(pair["MTG"]["age_at_death"])
            != _normalize_meta_value(pair["DLPFC"]["age_at_death"])
        ):
            cross_region_demographic += 1
        primary = donors.loc[donor]
        for item in pair.values():
            if _normalize_meta_value(item["sex"]) != _normalize_meta_value(primary["donor_sex"]):
                sex_vs_csv_sex += 1
            if _normalize_meta_value(item["sex"]) == _normalize_meta_value(primary["donor_gender"]):
                sex_matches_csv_gender += 1
            if _normalize_meta_value(item["age_at_death"]) != _normalize_meta_value(
                primary["donor_age_value"]
            ):
                age_vs_csv += 1
    if identity_failures:
        raise ValueError(f"Donor identity verification failed: {sorted(set(identity_failures))}")

    source_flagged = sorted(
        {
            info["donor"]
            for info in infos
            if str(info.get("severely_affected", "")).strip() in {"Y", "Yes", "True", "TRUE"}
        }
    )
    workbook_flagged = []
    workbook_available = WORKBOOK_PATH.is_file()
    if workbook_available:
        flags = read_workbook_severely_affected(WORKBOOK_PATH)
        workbook_flagged = sorted(
            donor
            for donor in selected
            if str(flags.get(donor, "")).strip() in {"Y", "Yes", "True", "TRUE"}
        )
    return {
        "identity_fields_verified": [
            "source_basename_donor_id",
            "h5ad_Donor_ID",
            "pinned_roster_donor_label",
            "native_Brain_Region",
        ],
        "pinned_donor_csv": str(DONOR_CSV.relative_to(PROJECT_ROOT)),
        "pinned_version_id": DONOR_CSV_VERSION_ID,
        "pinned_sha256": DONOR_CSV_SHA256,
        "n_csv_donors": int(donors.shape[0]),
        "selected_donors_on_pinned_roster": True,
        "demographic_audit": {
            "role": "audit_only_not_an_identity_guard",
            "n_objects_sex_differs_from_csv_donor_sex": sex_vs_csv_sex,
            "n_objects_h5ad_sex_equals_csv_donor_gender": sex_matches_csv_gender,
            "n_objects_age_differs_from_csv_donor_age_value": age_vs_csv,
            "n_donors_cross_region_sex_or_age_differ": cross_region_demographic,
        },
        "severely_affected_aggregate": {
            "n_selected_donors": len(selected),
            "n_selected_donors_flagged_in_source_objects": len(source_flagged),
            "n_selected_donors_flagged_in_workbook": len(workbook_flagged) if workbook_available else None,
            "workbook_available": workbook_available,
            "note": "Aggregate counts only; individual clinical fields are omitted.",
        },
    }


def summarize_obs(adata: ad.AnnData) -> dict:
    return {
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "n_donors": int(adata.obs["donor"].nunique()),
        "donors": sorted(adata.obs["donor"].astype(str).unique().tolist()),
        "regions": sorted(adata.obs["region"].astype(str).unique().tolist()),
        "labels": sorted(adata.obs["label"].astype(str).unique().tolist()),
        "n_labels": int(adata.obs["label"].nunique()),
        "nuclei_per_region": {
            str(key): int(value)
            for key, value in adata.obs["region"].value_counts().sort_index().items()
        },
        "nuclei_per_donor": {
            str(key): int(value)
            for key, value in adata.obs["donor"].value_counts().sort_index().items()
        },
        "nuclei_per_label": {
            str(key): int(value)
            for key, value in adata.obs["label"].value_counts().sort_index().items()
        },
    }


def discover_sources(n_donors: int, roster: pd.DataFrame) -> tuple[list[dict], list[str], dict]:
    objects = {}
    for region in REGIONS:
        prefix = f"{region['folder']}/RNAseq/donors_objects/"
        suffix = f"_SEAAD_{region['file_token']}_RNAseq_final-nuclei.{RELEASE}.h5ad"
        objects[region["region"]] = {
            Path(item["key"]).name.removesuffix(suffix): item
            for item in list_s3(prefix)
            if item["key"].endswith(suffix)
        }
    mtg, dlpfc = set(objects["MTG"]), set(objects["DLPFC"])
    paired = mtg & dlpfc
    if not paired <= set(roster.index):
        raise ValueError("Some paired S3 donor IDs are missing from the pinned roster.")
    if len(paired) < n_donors:
        raise ValueError(f"Only {len(paired)} paired donors are available.")

    selected = sorted(
        paired, key=lambda donor: (sum(region[donor]["size"] for region in objects.values()), donor)
    )[:n_donors]
    entries = []
    for donor in selected:
        for region in REGIONS:
            item = objects[region["region"]][donor]
            entries.append({
                "url": f"{S3_HTTPS}/{item['key']}",
                "s3_uri": f"s3://{S3_BUCKET}/{item['key']}",
                "etag": item["etag"],
                "last_modified": item["last_modified"],
                "listed_bytes": item["size"],
                "donor": donor,
                "region": region["region"],
                "native_region": region["native_region"],
            })
    cohort = {
        "n_source_donors_mtg": len(mtg),
        "n_source_donors_dlpfc": len(dlpfc),
        "n_overlap_donors": len(paired),
        "mtg_only_donors_excluded": sorted(mtg - dlpfc),
        "dlpfc_only_donors_excluded": sorted(dlpfc - mtg),
    }
    return entries, selected, cohort


def fetch_source(entry: dict, skip_download: bool) -> dict:
    region = next(item for item in REGIONS if item["region"] == entry["region"])
    key = f"{region['folder']}/RNAseq/donors_objects/{donor_object_name(region, entry['donor'])}"
    default_url = f"{S3_HTTPS}/{key}"
    version = entry.get("version_id")
    if version:
        default_url += "?" + urllib.parse.urlencode({"versionId": version})
    if entry["url"] != default_url:
        raise ValueError(f"Unexpected object URL for {entry['donor']} / {entry['region']}.")

    dest = RAW_DIR / Path(key).name
    downloaded = download_file(
        default_url, dest, entry["listed_bytes"], entry.get("sha256"), cache_only=skip_download
    )
    return {**entry, **downloaded}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-donors", type=int, default=N_DONORS)
    parser.add_argument("--subclass-cap", type=int, default=SUBCLASS_CAP)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--source-manifest", type=Path, help="Replay a recorded versioned cohort.")
    parser.add_argument("--manifest", type=Path, default=PROVENANCE_PATH, help="Write run provenance.")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    donors = load_donor_csv(DONOR_CSV)
    if args.source_manifest:
        recorded = json.loads(args.source_manifest.read_text(encoding="utf-8"))
        if recorded["dataset"]["release"] != RELEASE:
            raise ValueError("The manifest does not match the configured SEA-AD release.")
        requested = recorded["source_files"]
        selected_donors = recorded["selection"]["selected_donors"]
        subclass_cap = recorded["selection"]["subclass_cap"]
        cohort = recorded["dataset"]
        expected_pairs = [(donor, region["region"]) for donor in selected_donors for region in REGIONS]
        if [(entry["donor"], entry["region"]) for entry in requested] != expected_pairs:
            raise ValueError("Recorded source files do not cover every ordered donor-region pair.")
        if any(not entry.get("version_id") or not entry.get("sha256") for entry in requested):
            raise ValueError("Recorded source files must have pinned versions and SHA-256 hashes.")
    else:
        selected_count = args.n_donors
        if selected_count < MIN_DONORS:
            raise ValueError(f"Need at least {MIN_DONORS} paired donors.")
        requested, selected_donors, cohort = discover_sources(selected_count, donors)
        subclass_cap = args.subclass_cap

    if subclass_cap < 1:
        raise ValueError("The subclass cap must be positive.")
    if len(set(selected_donors)) != len(selected_donors) or not set(selected_donors) <= set(donors.index):
        raise ValueError("Selected donors must be unique members of the pinned roster.")
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        source_files = list(pool.map(lambda entry: fetch_source(entry, args.skip_download), requested))

    pieces = []
    infos = []
    region_by_name = {region["region"]: region for region in REGIONS}
    for entry in source_files:
        piece, info = subset_donor_object(
            PROJECT_ROOT / entry["path"], region_by_name[entry["region"]], entry["donor"], subclass_cap
        )
        pieces.append(piece)
        infos.append(info)

    gene_alignment = verify_gene_alignment(infos)
    metadata_check = verify_donor_identity(infos, donors, selected_donors)

    bounded = ad.concat(pieces, join="inner", merge="same", index_unique=None)
    if list(bounded.obs.columns) != ["donor", "region", "label"]:
        bounded.obs = bounded.obs.loc[:, ["donor", "region", "label"]]
    if not bounded.obs_names.is_unique:
        raise ValueError("Namespaced cell IDs are not unique after concatenation.")
    if bounded.obs["donor"].nunique() < MIN_DONORS:
        raise RuntimeError("Bounded dataset has fewer than 5 paired donors.")
    if set(bounded.obs["region"]) != {"MTG", "DLPFC"}:
        raise RuntimeError("Bounded dataset does not contain both requested regions.")

    bounded.X = sparse.csr_matrix(bounded.X, dtype=np.int32)
    bounded.X.sort_indices()
    bounded.obs["donor"] = bounded.obs["donor"].astype(str)
    bounded.obs["region"] = bounded.obs["region"].astype(str)
    bounded.obs["label"] = bounded.obs["label"].astype(str)
    bounded.write_h5ad(BOUNDED_PATH, compression="gzip")

    summary = summarize_obs(bounded)
    provenance = {
        "created_utc": utc_now(),
        "script": "prepare_data.py",
        "output": {
            "bounded_h5ad": str(BOUNDED_PATH.relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(BOUNDED_PATH),
            "bytes": BOUNDED_PATH.stat().st_size,
            "n_obs": summary["n_obs"],
            "n_vars": summary["n_vars"],
            "obs_columns": ["donor", "region", "label"],
            "matrix": "adata.X sparse CSR raw UMI counts from layers['UMIs']",
            "cell_id_namespace": "region:source_cell_id",
        },
        "dataset": {
            "name": "SEA-AD Multiregion snRNA-seq",
            "release": RELEASE,
            "regions": [
                {
                    "output_region": info["region"],
                    "native_brain_region": info["native_region"],
                    "anatomy": info["anatomy"],
                    "s3_prefix": f"s3://{S3_BUCKET}/{info['folder']}/RNAseq/donors_objects/",
                }
                for info in REGIONS
            ],
            "n_source_donors_mtg": cohort["n_source_donors_mtg"],
            "n_source_donors_dlpfc": cohort["n_source_donors_dlpfc"],
            "n_overlap_donors": cohort["n_overlap_donors"],
            "mtg_only_donors_excluded": cohort["mtg_only_donors_excluded"],
            "dlpfc_only_donors_excluded": cohort["dlpfc_only_donors_excluded"],
            "genome_reference": "10x Genomics 2020-A human reference; 36,601 features",
            "object_type": "final-nuclei",
        },
        "label_resolution": {
            "output_label": LABEL_FIELD,
            "reason": (
                "Subclass is the shared SEA-AD taxonomy level across MTG and DFC. "
                "Class has only three labels, and some Supertypes are region-restricted."
            ),
        },
        "selection": {
            "donor_universe": "donors with both MTG and DFC 2026-06-22 final-nuclei objects",
            "donor_rule": (
                "rank overlapping donors by combined MTG+DFC object bytes, then donor ID, "
                f"and keep the first {len(selected_donors)} to bound download size"
            ),
            "selected_donors": selected_donors,
            "coverage_caveat": (
                "The bounded set uses the smallest paired donor objects, not a random or "
                "full-cohort sample. Small files can reflect lower yield or more severely "
                "affected donors. Four MTG donors lack a DFC object and were excluded."
            ),
            "nucleus_rule": (
                "Open each donor object backed, keep nuclei marked Used in analysis when "
                "present, and retain the first subclass_cap nuclei per donor/region/Subclass "
                "after sorting source cell IDs."
            ),
            "subclass_cap": subclass_cap,
            "input_and_retained_counts": [
                {
                    key: value
                    for key, value in info.items()
                    if key
                    not in {
                        "gene_ids",
                        "gene_names",
                        "sex",
                        "gender",
                        "age_at_death",
                        "severely_affected",
                    }
                }
                for info in infos
            ],
            "bounded_summary": summary,
        },
        "metadata_verification": metadata_check,
        "feature_alignment": gene_alignment,
        "licenses": {
            "sea_ad_aws_processed_matrices": {
                "aws_registry": "https://alleninstitute.org/legal/terms-use/",
                "abc_atlas_multiregion": "CC BY-NC 4.0",
                "urls": [
                    "https://alleninstitute.org/legal/terms-of-use",
                    "https://registry.opendata.aws/allen-sea-ad-atlas/",
                    "https://alleninstitute.github.io/abc_atlas_access/descriptions/SEA-AD-Multiregion-10X.html",
                    "https://creativecommons.org/licenses/by-nc/4.0/",
                ],
            }
        },
        "citations": [
            "Gabitto, Travaglini et al., Nature Neuroscience 2024, doi:10.1038/s41593-024-01774-5",
            "Travaglini, Gabitto, Ding et al., bioRxiv 2026, doi:10.64898/2026.07.01.734821",
        ],
        "primary_sources": {
            "bucket": f"s3://{S3_BUCKET}/",
            "donor_csv_url": DONOR_CSV_URL,
            "donor_csv_version_id": DONOR_CSV_VERSION_ID,
            "donor_csv_sha256": DONOR_CSV_SHA256,
            "workbook_url": WORKBOOK_URL,
            "workbook_sha256": sha256_file(WORKBOOK_PATH) if WORKBOOK_PATH.is_file() else None,
            "dlpfc_folder_note": (
                "DLPFC/RNAseq/README.md states that files moved to PFC/RNAseq/. "
                "Native Brain Region values in the DFC objects are DFC."
            ),
        },
        "source_files": source_files,
    }
    manifest_path = args.manifest if args.manifest.is_absolute() else PROJECT_ROOT / args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if manifest_path.resolve() != PROVENANCE_PATH.resolve():
        PROVENANCE_PATH.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "bounded_h5ad": str(BOUNDED_PATH),
                "n_obs": summary["n_obs"],
                "n_vars": summary["n_vars"],
                "n_donors": summary["n_donors"],
                "regions": summary["regions"],
                "n_labels": summary["n_labels"],
                "subclass_cap": subclass_cap,
                "sha256": provenance["output"]["sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
