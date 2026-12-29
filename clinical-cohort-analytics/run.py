"""Download the pinned OHDSI extracts and publish aggregate cohort outputs."""
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import duckdb

ROOT = Path(__file__).resolve().parent
REVISION = "360e8d492a54226ce34d86e3df33d5e3f6ba09b0"
SOURCE = "https://raw.githubusercontent.com/OHDSI/Tutorial-ETL/" + REVISION
FILES = {
    "person": ("syntheaCDM", "516a224837c6d998e0bfb0aa3d4be6535adc536a116104d67ce1ad4ea105fa80"),
    "condition_occurrence": ("syntheaCDM", "5bbbcc7d516b8879ffd01cbe578712492911fa5249943d32d60adf61f9892459"),
    "observation_period": ("syntheaCDM", "7b4b8d6ef3969e80f35d1804d785f68664015158843089c0f2d046f4853c4d5c"),
    "visit_occurrence": ("syntheaCDM", "3a6973fa4357eddfcc6cf617c2881a3237b5e15ee9e893ba13c01158d0f13b72"),
    "concept_ancestor": ("vocabulary", "6cedb0e4130661569ca048ca24a3354271bf10978daddd2c90bf2aa63a59acb0"),
}
COLUMNS = {
    "person": ("person_id",),
    "condition_occurrence": (
        "condition_occurrence_id", "person_id", "condition_concept_id", "condition_start_date",
    ),
    "observation_period": (
        "observation_period_id", "person_id", "observation_period_start_date", "observation_period_end_date",
    ),
    "visit_occurrence": ("visit_occurrence_id", "person_id", "visit_start_date"),
    "concept_ancestor": ("ancestor_concept_id", "descendant_concept_id"),
}
STAGES = ("source_persons", "indexed", "baseline_365", "eligible_90", "followed_90")


def verified_input(table):
    folder, expected = FILES[table]
    path = ROOT / "data" / f"{table}.csv"
    if path.exists():
        with path.open("rb") as source_file:
            actual = hashlib.file_digest(source_file, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {path}. Remove the file and rerun.")
        return path

    with urlopen(f"{SOURCE}/data/{folder}/{path.name}", timeout=45) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for download {path.name}")
    path.parent.mkdir(exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            output.write(contents)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def load_inputs(connection):
    for table, names in COLUMNS.items():
        expressions = []
        for name in names:
            if name.endswith("_date"):
                expressions.append(f"CAST(strptime({name}, '%Y%m%d') AS DATE) AS {name}")
            else:
                expressions.append(f"CAST({name} AS BIGINT) AS {name}")
        connection.execute(
            f"CREATE TABLE {table} AS SELECT {', '.join(expressions)} "
            "FROM read_csv(?, header = true, all_varchar = true, delim = ',')",
            [str(verified_input(table))],
        )


def export(connection, result, query):
    cursor = connection.execute(query)
    path = ROOT / "results" / f"{result}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file, lineterminator="\n")
        writer.writerow(column[0] for column in cursor.description)
        writer.writerows(cursor.fetchall())


def main():
    with duckdb.connect() as connection:
        load_inputs(connection)
        connection.execute((ROOT / "sql" / "cohort.sql").read_text(encoding="utf-8"))
        stage_list = ", ".join(f"'{stage}'" for stage in STAGES)
        export(connection, "attrition", f"SELECT * FROM attrition ORDER BY list_position([{stage_list}], stage)")
        export(
            connection,
            "sensitivity",
            "SELECT * FROM sensitivity ORDER BY cohort_basis <> 'window_eligible', window_days",
        )


if __name__ == "__main__":
    main()
