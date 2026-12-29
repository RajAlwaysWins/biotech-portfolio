# Recorded follow-up after first recorded type 2 diabetes

This project asks how many people in a small synthetic OMOP dataset had a recorded encounter within 90 days after their first recorded type 2 diabetes diagnosis. The index uses a single standard type 2 diabetes concept as its anchor to make the example easy to audit. I used all 109 people in OHDSI's small Tutorial-ETL export. That kept the denominator reproducible and was sufficient to show observation-related attrition, people with and without recorded visits, and differences across follow-up windows.

A synthetic medical record is a computer-generated history of diagnoses and visits for a simulated patient. OMOP (Observational Medical Outcomes Partnership) is a common data model that organizes health records into standard tables and concepts so analyses can be shared and audited. Observation periods mark time when events are expected to be available in the dataset, though they cannot guarantee complete capture.

Open [the static report](index.html) in a browser. The [SQL](sql/cohort.sql), [flow diagram](assets/cohort-flow.svg), and aggregate [attrition](results/attrition.csv) and [window sensitivity](results/sensitivity.csv) CSVs are available alongside the report.

## Cohort and outcome

1. **Index once per person.** Find the earliest dated `condition_occurrence` with standard type 2 diabetes concept `201826` or a descendant present in `concept_ancestor`. Break same-day ties with the smallest `condition_occurrence_id`. A later diagnosis never replaces the first record because of observation eligibility.
2. **Require continuous documented observation.** For baseline, one `observation_period` must start on or before index minus 365 days and end on or after the index. For the 90-day analysis, one period must meet that start requirement and end on or after index plus 90 days. Both coverage bounds are inclusive. The pipeline uses individual periods as supplied, including dates from people with limited follow-up.
3. **Count recorded visits.** Count `visit_occurrence` rows for any reason and any setting by start date on days 1 through 90, inclusive. Day 0 is excluded because a date alone does not establish ordering within the diagnosis day. A visit beginning earlier and overlapping the window does not qualify. Deduplicate by visit identifier within person and window. Distinct identifiers on the same day can represent separate visits. Keep eligible people with no visit in the denominator.
4. **Vary the follow-up window.** Repeat for 30 and 180 days. The window-eligible analysis uses the coverage rule for each window separately. The common-cohort analysis takes only people eligible through day 180 and computes all three outcomes for that fixed group.

The SQL fits the meaning of condition, visit start date, observation period, and vocabulary ancestry in the [OHDSI OMOP CDM 5.4 reference](https://ohdsi.github.io/CommonDataModel/cdm54.html). OHDSI documents `201826` as the standard concept for type 2 diabetes and discusses observation periods as a proxy for having events available to record. [OMOP CDM FAQ](https://ohdsi.github.io/CommonDataModel/faq)

## Results

| Stage | People | Change from prior stage |
| --- | ---: | --- |
| In source | 109 | |
| First recorded type 2 diabetes | 8 | 101 had no qualifying record |
| 365-day baseline through index | 8 | 0 lacked baseline |
| Full 90-day observation | 7 | 1 had insufficient post-index observation |
| At least one recorded visit by day 90 | 4 | 3 eligible people had no recorded visit |

**Four of seven eligible people (57.1%)** had at least one recorded visit in the 90-day window, contributing 17 distinct person-visit pairs. The only person excluded after indexing had 15 days of observation after the index. The same seven people qualified at 30, 90, and 180 days, so both denominator definitions returned the same results on this release.

| Window | Eligible | With a visit | Distinct encounters | Share |
| --- | ---: | ---: | ---: | ---: |
| 30 days | 7 | 3 | 9 | 42.9% |
| 90 days | 7 | 4 | 17 | 57.1% |
| 180 days | 7 | 4 | 21 | 57.1% |

All three eligible people without a post-index visit by day 90 had a visit on the index day. The pipeline picked up the first follow-up visit for one additional person between days 31 and 90. It picked up four additional encounters between days 91 and 180, all among people already counted at day 90. The fixture tests verify that the two denominator definitions can diverge when observation ends between the selected windows.

## Provenance and reuse

- The source is the New Jersey synthetic sample packaged by OHDSI's Tutorial-ETL, pinned to commit `360e8d492a54226ce34d86e3df33d5e3f6ba09b0`. Its CDM metadata reports Synthea 3.3.0, OMOP CDM 5.4, source and CDM release date 2025-10-07, and vocabulary version `v5.0 27-AUG-25`. [Pinned input tree](https://github.com/OHDSI/Tutorial-ETL/tree/360e8d492a54226ce34d86e3df33d5e3f6ba09b0/data) · [Pinned CDM metadata](https://github.com/OHDSI/Tutorial-ETL/blob/360e8d492a54226ce34d86e3df33d5e3f6ba09b0/data/syntheaCDM/cdm_source.csv)
- The runner downloads five files and validates each one against a recorded SHA-256 checksum. This release contains 109 person, 2,222 condition, 109 observation period, 9,923 visit, and 302,189 vocabulary ancestry rows. It reads only the columns required for the analysis and converts the export's YYYYMMDD dates to DuckDB `DATE` values. DuckDB runs in memory. [Download manifest and loader](run.py)
- The pinned `concept.csv` identifies `201826` as standard SNOMED type 2 diabetes mellitus. The tutorial ancestry extract contributes no non-self descendants for this concept. All eight matching condition records used the anchor, one per person. The test fixture exercises descendants and deduplication separately from the tutorial data. [Pinned concept table](https://github.com/OHDSI/Tutorial-ETL/blob/360e8d492a54226ce34d86e3df33d5e3f6ba09b0/data/vocabulary/concept.csv)
- The OHDSI tutorial repository carries Apache-2.0. Vocabulary components may have their own terms. Reuse of the upstream extracts and vocabulary should follow their applicable terms. This project distributes aggregate results and original analysis artifacts. The project has no separate license grant. [Tutorial repository license](https://github.com/OHDSI/Tutorial-ETL/blob/360e8d492a54226ce34d86e3df33d5e3f6ba09b0/LICENSE) · [OHDSI vocabulary access and terms](https://athena.ohdsi.org/vocabulary/list)

## Limitations

- The counts describe generated encounter schedules, tutorial ETL, and the pipeline rules. Seven eligible people give a transparent example with coarse percentages. The results cannot establish a real-world follow-up rate or evaluate care quality.
- The earliest qualifying diagnosis record is an index for analysis. This demonstration covers the specified type 2 diabetes concept hierarchy. It can miss people whose only diagnosis is coded elsewhere, including some diabetes complication codes. It does not establish disease onset or incidence. The 365-day rule concerns recorded observation and does not validate disease-free time.
- Eligibility requires future coverage by design. This restricts the denominator to people observable through each window and can select for longer records. The ETL's observation dates cannot show that all care was captured. A recorded visit can concern any condition, so the endpoint does not identify diabetes-specific care. No recorded visit means no qualifying row was found in this export.
- Local SQL fixtures introduce repeated keys, same-day ties, gaps, exact boundaries, and different observation horizons on purpose. The small public run has limited variety in those cases.

## Rerun

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```sh
cd clinical-cohort-analytics
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python run.py
.venv/bin/python build_page.py
.venv/bin/python -m unittest discover -s tests -v
```

The first run needs network access to GitHub. Later runs reuse the verified files in `data/`. The analysis regenerates the two result CSVs. The page builder uses those CSVs to regenerate the HTML, cohort flow, and sensitivity figure. The tests use isolated fixtures for cohort SQL, empty report rendering, and concurrent input caching. They run without a network connection. The dependency is pinned to [DuckDB 1.5.0](https://duckdb.org/2026/03/09/announcing-duckdb-150).

To use the SQL with a different OMOP database, make the five required tables available in the DuckDB connection's search path with the integer identifiers and `DATE` columns listed in the loader. Run [the cohort SQL](sql/cohort.sql) and query `index_cohort`, `cohort_followup`, `attrition`, and `sensitivity`. The first two views contain person-level audit records. The published CSVs contain aggregates only.
