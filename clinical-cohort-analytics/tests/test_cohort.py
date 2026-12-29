"""Targeted DuckDB tests for the type 2 diabetes cohort SQL contract."""

from __future__ import annotations

import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_PATH = PROJECT_ROOT / "sql" / "cohort.sql"

T2DM = 201826
T2DM_DESCENDANT = 443238  # fictional descendant used only in fixtures
NON_T2DM = 201820  # diabetes mellitus, not under the 201826 fixture hierarchy

WINDOWS = (30, 90, 180)
ATTRITION_STAGES = (
    "source_persons",
    "indexed",
    "baseline_365",
    "eligible_90",
    "followed_90",
)
SENSITIVITY_BASES = ("window_eligible", "common_180")


def as_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    return value


def fetch_dicts(con, sql):
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


class CohortSqlTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sql_text = SQL_PATH.read_text(encoding="utf-8")

    def setUp(self):
        self.con = duckdb.connect(database=":memory:")
        self._create_input_tables()
        self._insert_concept_hierarchy()

    def tearDown(self):
        self.con.close()

    def _create_input_tables(self):
        # Extra OMOP-like columns confirm the SQL does not require a stripped schema.
        self.con.execute(
            """
            CREATE TABLE person (
                person_id INTEGER,
                gender_concept_id INTEGER,
                year_of_birth INTEGER
            );
            CREATE TABLE condition_occurrence (
                condition_occurrence_id INTEGER,
                person_id INTEGER,
                condition_concept_id INTEGER,
                condition_start_date DATE,
                condition_end_date DATE,
                visit_occurrence_id INTEGER
            );
            CREATE TABLE observation_period (
                observation_period_id INTEGER,
                person_id INTEGER,
                observation_period_start_date DATE,
                observation_period_end_date DATE,
                period_type_concept_id INTEGER
            );
            CREATE TABLE visit_occurrence (
                visit_occurrence_id INTEGER,
                person_id INTEGER,
                visit_start_date DATE,
                visit_end_date DATE,
                visit_concept_id INTEGER
            );
            CREATE TABLE concept_ancestor (
                ancestor_concept_id INTEGER,
                descendant_concept_id INTEGER,
                min_levels_of_separation INTEGER,
                max_levels_of_separation INTEGER
            );
            """
        )

    def _insert_concept_hierarchy(self):
        self.con.executemany(
            """
            INSERT INTO concept_ancestor
            VALUES (?, ?, ?, ?)
            """,
            [
                (T2DM, T2DM, 0, 0),
                (T2DM, T2DM_DESCENDANT, 1, 1),
                (NON_T2DM, NON_T2DM, 0, 0),
            ],
        )

    def add_person(self, person_id):
        self.con.execute(
            "INSERT INTO person VALUES (?, 8507, 1970)",
            [person_id],
        )

    def add_condition(self, occurrence_id, person_id, concept_id, start_date):
        self.con.execute(
            "INSERT INTO condition_occurrence VALUES (?, ?, ?, ?, NULL, NULL)",
            [occurrence_id, person_id, concept_id, start_date],
        )

    def add_observation(self, period_id, person_id, start_date, end_date):
        self.con.execute(
            "INSERT INTO observation_period VALUES (?, ?, ?, ?, 44814724)",
            [period_id, person_id, start_date, end_date],
        )

    def add_visit(self, visit_id, person_id, start_date):
        self.con.execute(
            "INSERT INTO visit_occurrence VALUES (?, ?, ?, ?, 9202)",
            [visit_id, person_id, start_date, start_date],
        )

    def covering_period(self, index_date, window_days, extra_before=0, extra_after=0):
        start = index_date - timedelta(days=365 + extra_before)
        end = index_date + timedelta(days=window_days + extra_after)
        return start, end

    def run_cohort_sql(self):
        self.con.execute(self.sql_text)

    def index_rows(self):
        rows = fetch_dicts(
            self.con,
            """
            SELECT person_id, index_date, index_condition_occurrence_id
            FROM index_cohort
            ORDER BY person_id
            """,
        )
        for row in rows:
            row["index_date"] = as_date(row["index_date"])
        return rows

    def followup_rows(self):
        rows = fetch_dicts(
            self.con,
            """
            SELECT person_id, index_date, window_days, visit_count
            FROM cohort_followup
            ORDER BY person_id, window_days
            """,
        )
        for row in rows:
            row["index_date"] = as_date(row["index_date"])
        return rows

    def attrition_map(self):
        rows = fetch_dicts(self.con, "SELECT stage, people FROM attrition")
        return {row["stage"]: row["people"] for row in rows}

    def sensitivity_map(self):
        rows = fetch_dicts(
            self.con,
            """
            SELECT cohort_basis, window_days, eligible_people, followed_people, encounter_count
            FROM sensitivity
            """,
        )
        return {(row["cohort_basis"], row["window_days"]): row for row in rows}

    def followup_count(self, person_id, window_days):
        matches = [
            row
            for row in self.followup_rows()
            if row["person_id"] == person_id and row["window_days"] == window_days
        ]
        self.assertEqual(len(matches), 1, matches)
        return matches[0]["visit_count"]

    def test_views_expose_contract_columns(self):
        self.add_person(1)
        index_date = date(2020, 6, 15)
        self.add_condition(10, 1, T2DM, index_date)
        start, end = self.covering_period(index_date, 180)
        self.add_observation(1, 1, start, end)
        self.run_cohort_sql()

        self.assertEqual(
            [item[0] for item in self.con.execute("SELECT * FROM index_cohort").description],
            ["person_id", "index_date", "index_condition_occurrence_id"],
        )
        self.assertEqual(
            [item[0] for item in self.con.execute("SELECT * FROM cohort_followup").description],
            ["person_id", "index_date", "window_days", "visit_count"],
        )
        self.assertEqual(
            [item[0] for item in self.con.execute("SELECT * FROM attrition").description],
            ["stage", "people"],
        )
        self.assertEqual(
            [item[0] for item in self.con.execute("SELECT * FROM sensitivity").description],
            [
                "cohort_basis",
                "window_days",
                "eligible_people",
                "followed_people",
                "encounter_count",
            ],
        )

    def test_empty_cohort_emits_zero_aggregate_rows(self):
        self.run_cohort_sql()

        self.assertEqual(self.index_rows(), [])
        self.assertEqual(self.followup_rows(), [])

        attrition = fetch_dicts(self.con, "SELECT stage, people FROM attrition")
        self.assertEqual({row["stage"] for row in attrition}, set(ATTRITION_STAGES))
        self.assertEqual(len(attrition), len(ATTRITION_STAGES))
        for row in attrition:
            self.assertEqual(row["people"], 0, row)

        sensitivity = fetch_dicts(
            self.con,
            """
            SELECT cohort_basis, window_days, eligible_people, followed_people, encounter_count
            FROM sensitivity
            """,
        )
        expected_keys = {(basis, window) for basis in SENSITIVITY_BASES for window in WINDOWS}
        actual_keys = {(row["cohort_basis"], row["window_days"]) for row in sensitivity}
        self.assertEqual(actual_keys, expected_keys)
        self.assertEqual(len(sensitivity), len(expected_keys))
        for row in sensitivity:
            self.assertEqual(row["eligible_people"], 0, row)
            self.assertEqual(row["followed_people"], 0, row)
            self.assertEqual(row["encounter_count"], 0, row)

    def test_source_persons_without_qualifying_diagnosis_are_not_indexed(self):
        self.add_person(1)
        self.add_person(2)
        self.add_condition(20, 2, NON_T2DM, date(2020, 3, 1))
        self.add_observation(1, 1, date(2018, 1, 1), date(2022, 1, 1))
        self.add_observation(2, 2, date(2018, 1, 1), date(2022, 1, 1))
        self.run_cohort_sql()

        self.assertEqual(self.index_rows(), [])
        self.assertEqual(self.followup_rows(), [])
        attrition = self.attrition_map()
        self.assertEqual(attrition["source_persons"], 2)
        self.assertEqual(attrition["indexed"], 0)
        self.assertEqual(attrition["baseline_365"], 0)
        self.assertEqual(attrition["eligible_90"], 0)
        self.assertEqual(attrition["followed_90"], 0)

    def test_descendant_concept_qualifies_and_unrelated_concept_does_not(self):
        self.add_person(1)
        self.add_person(2)
        index_date = date(2020, 6, 15)
        self.add_condition(11, 1, T2DM_DESCENDANT, index_date)
        self.add_condition(12, 2, NON_T2DM, index_date)
        start, end = self.covering_period(index_date, 180)
        self.add_observation(1, 1, start, end)
        self.add_observation(2, 2, start, end)
        self.run_cohort_sql()

        self.assertEqual(
            self.index_rows(),
            [
                {
                    "person_id": 1,
                    "index_date": index_date,
                    "index_condition_occurrence_id": 11,
                }
            ],
        )

    def test_index_uses_earliest_date_then_smallest_occurrence_id(self):
        self.add_person(1)
        later = date(2021, 1, 10)
        earliest = date(2020, 4, 2)
        self.add_condition(30, 1, T2DM, later)
        self.add_condition(22, 1, T2DM, earliest)
        self.add_condition(21, 1, T2DM_DESCENDANT, earliest)
        start, end = self.covering_period(earliest, 180)
        self.add_observation(1, 1, start, end)
        self.run_cohort_sql()

        self.assertEqual(
            self.index_rows(),
            [
                {
                    "person_id": 1,
                    "index_date": earliest,
                    "index_condition_occurrence_id": 21,
                }
            ],
        )

    def test_ineligible_first_index_is_never_replaced_by_later_diagnosis(self):
        self.add_person(1)
        first_index = date(2019, 5, 1)
        later_index = date(2021, 5, 1)
        self.add_condition(40, 1, T2DM, first_index)
        self.add_condition(41, 1, T2DM, later_index)
        # Observation starts on the first diagnosis, so the 365-day baseline fails.
        # The later diagnosis would have been eligible if re-indexing were allowed.
        self.add_observation(1, 1, first_index, date(2022, 12, 31))
        self.add_visit(100, 1, later_index + timedelta(days=10))
        self.run_cohort_sql()

        self.assertEqual(
            self.index_rows(),
            [
                {
                    "person_id": 1,
                    "index_date": first_index,
                    "index_condition_occurrence_id": 40,
                }
            ],
        )
        self.assertEqual(self.followup_rows(), [])
        attrition = self.attrition_map()
        self.assertEqual(attrition["indexed"], 1)
        self.assertEqual(attrition["baseline_365"], 0)
        self.assertEqual(attrition["eligible_90"], 0)

    def test_observation_coverage_must_come_from_one_inclusive_period(self):
        self.add_person(1)
        index_date = date(2020, 6, 15)
        self.add_condition(50, 1, T2DM, index_date)
        baseline_start = index_date - timedelta(days=365)
        # Two periods jointly cover baseline through day 90, but neither period does.
        self.add_observation(1, 1, baseline_start, index_date)
        self.add_observation(2, 1, index_date + timedelta(days=1), index_date + timedelta(days=90))
        self.add_visit(200, 1, index_date + timedelta(days=5))
        self.run_cohort_sql()

        self.assertEqual(len(self.index_rows()), 1)
        self.assertEqual(self.followup_rows(), [])
        attrition = self.attrition_map()
        self.assertEqual(attrition["baseline_365"], 1)
        self.assertEqual(attrition["eligible_90"], 0)

    def test_observation_boundaries_are_inclusive(self):
        index_date = date(2020, 6, 15)
        baseline_start = index_date - timedelta(days=365)

        self.add_person(1)
        self.add_condition(61, 1, T2DM, index_date)
        self.add_observation(1, 1, baseline_start, index_date + timedelta(days=90))

        self.add_person(2)
        self.add_condition(62, 2, T2DM, index_date)
        self.add_observation(2, 2, baseline_start + timedelta(days=1), index_date + timedelta(days=90))

        self.add_person(3)
        self.add_condition(63, 3, T2DM, index_date)
        self.add_observation(3, 3, baseline_start, index_date + timedelta(days=89))

        self.run_cohort_sql()

        followup_people = {(row["person_id"], row["window_days"]) for row in self.followup_rows()}
        self.assertIn((1, 90), followup_people)
        self.assertNotIn((2, 30), followup_people)
        self.assertNotIn((2, 90), followup_people)
        self.assertIn((3, 30), followup_people)
        self.assertNotIn((3, 90), followup_people)

        attrition = self.attrition_map()
        self.assertEqual(attrition["indexed"], 3)
        self.assertEqual(attrition["baseline_365"], 2)
        self.assertEqual(attrition["eligible_90"], 1)

    def test_window_eligibility_is_selected_independently(self):
        index_date = date(2020, 6, 15)
        self.add_person(1)
        self.add_condition(70, 1, T2DM, index_date)
        start, _ = self.covering_period(index_date, 0)
        self.add_observation(1, 1, start, index_date + timedelta(days=30))
        self.add_visit(300, 1, index_date + timedelta(days=10))
        self.add_visit(301, 1, index_date + timedelta(days=40))
        self.run_cohort_sql()

        windows = {row["window_days"] for row in self.followup_rows() if row["person_id"] == 1}
        self.assertEqual(windows, {30})
        self.assertEqual(self.followup_count(1, 30), 1)

        sensitivity = self.sensitivity_map()
        self.assertEqual(sensitivity[("window_eligible", 30)]["eligible_people"], 1)
        self.assertEqual(sensitivity[("window_eligible", 90)]["eligible_people"], 0)
        self.assertEqual(sensitivity[("window_eligible", 180)]["eligible_people"], 0)
        self.assertEqual(sensitivity[("common_180", 30)]["eligible_people"], 0)
        self.assertEqual(sensitivity[("common_180", 90)]["eligible_people"], 0)
        self.assertEqual(sensitivity[("common_180", 180)]["eligible_people"], 0)

    def test_visits_count_after_index_day_through_inclusive_endpoint(self):
        index_date = date(2020, 6, 15)
        self.add_person(1)
        self.add_condition(80, 1, T2DM, index_date)
        start, end = self.covering_period(index_date, 180)
        self.add_observation(1, 1, start, end)
        self.add_visit(400, 1, index_date)
        self.add_visit(401, 1, index_date + timedelta(days=1))
        self.add_visit(402, 1, index_date + timedelta(days=30))
        self.add_visit(403, 1, index_date + timedelta(days=31))
        self.add_visit(404, 1, index_date + timedelta(days=90))
        self.add_visit(405, 1, index_date + timedelta(days=91))
        self.add_visit(406, 1, index_date + timedelta(days=180))
        self.add_visit(407, 1, index_date + timedelta(days=181))
        self.add_visit(408, 1, index_date - timedelta(days=1))
        self.run_cohort_sql()

        self.assertEqual(self.followup_count(1, 30), 2)
        self.assertEqual(self.followup_count(1, 90), 4)
        self.assertEqual(self.followup_count(1, 180), 6)

    def test_visit_counts_are_distinct_by_visit_id_and_person(self):
        index_date = date(2020, 6, 15)
        self.add_person(1)
        self.add_person(2)
        self.add_condition(90, 1, T2DM, index_date)
        start, end = self.covering_period(index_date, 180)
        self.add_observation(1, 1, start, end)
        visit_day = index_date + timedelta(days=7)
        self.add_visit(500, 1, visit_day)
        self.add_visit(500, 1, visit_day)
        self.add_visit(501, 2, visit_day)
        self.run_cohort_sql()

        self.assertEqual(self.followup_count(1, 30), 1)
        self.assertEqual(self.followup_count(1, 90), 1)
        self.assertEqual(self.followup_count(1, 180), 1)

    def test_eligible_people_with_zero_visits_remain_in_followup(self):
        index_date = date(2020, 6, 15)
        self.add_person(1)
        self.add_condition(95, 1, T2DM, index_date)
        start, end = self.covering_period(index_date, 180)
        self.add_observation(1, 1, start, end)
        self.run_cohort_sql()

        self.assertEqual(self.followup_count(1, 30), 0)
        self.assertEqual(self.followup_count(1, 90), 0)
        self.assertEqual(self.followup_count(1, 180), 0)
        attrition = self.attrition_map()
        self.assertEqual(attrition["eligible_90"], 1)
        self.assertEqual(attrition["followed_90"], 0)

    def test_attrition_and_sensitivity_on_mixed_tiny_cohort(self):
        index_date = date(2020, 6, 15)

        # Person 1: eligible through 180, visits on day 10 and day 100.
        self.add_person(1)
        self.add_condition(101, 1, T2DM, index_date)
        start, end = self.covering_period(index_date, 180)
        self.add_observation(1, 1, start, end)
        self.add_visit(601, 1, index_date + timedelta(days=10))
        self.add_visit(602, 1, index_date + timedelta(days=100))

        # Person 2: eligible through 90 only, one visit on day 20.
        self.add_person(2)
        self.add_condition(102, 2, T2DM, index_date)
        start90, _ = self.covering_period(index_date, 0)
        self.add_observation(2, 2, start90, index_date + timedelta(days=90))
        self.add_visit(603, 2, index_date + timedelta(days=20))

        # Person 3: eligible for 30 only; the day-5 visit counts in that window.
        self.add_person(3)
        self.add_condition(103, 3, T2DM, index_date)
        self.add_observation(3, 3, index_date - timedelta(days=365), index_date + timedelta(days=30))
        self.add_visit(604, 3, index_date + timedelta(days=5))

        # Person 4: source person with no qualifying diagnosis.
        self.add_person(4)
        self.add_observation(4, 4, date(2018, 1, 1), date(2022, 1, 1))

        self.run_cohort_sql()

        attrition = self.attrition_map()
        self.assertEqual(attrition["source_persons"], 4)
        self.assertEqual(attrition["indexed"], 3)
        self.assertEqual(attrition["baseline_365"], 3)
        self.assertEqual(attrition["eligible_90"], 2)
        self.assertEqual(attrition["followed_90"], 2)

        followup = {
            (row["person_id"], row["window_days"]): row["visit_count"]
            for row in self.followup_rows()
        }
        self.assertEqual(followup[(1, 30)], 1)
        self.assertEqual(followup[(1, 90)], 1)
        self.assertEqual(followup[(1, 180)], 2)
        self.assertEqual(followup[(2, 30)], 1)
        self.assertEqual(followup[(2, 90)], 1)
        self.assertNotIn((2, 180), followup)
        self.assertEqual(followup[(3, 30)], 1)
        self.assertNotIn((3, 90), followup)
        self.assertNotIn((4, 30), followup)

        sensitivity = self.sensitivity_map()
        self.assertEqual(
            sensitivity[("window_eligible", 30)],
            {
                "cohort_basis": "window_eligible",
                "window_days": 30,
                "eligible_people": 3,
                "followed_people": 3,
                "encounter_count": 3,
            },
        )
        self.assertEqual(
            sensitivity[("window_eligible", 90)],
            {
                "cohort_basis": "window_eligible",
                "window_days": 90,
                "eligible_people": 2,
                "followed_people": 2,
                "encounter_count": 2,
            },
        )
        self.assertEqual(
            sensitivity[("window_eligible", 180)],
            {
                "cohort_basis": "window_eligible",
                "window_days": 180,
                "eligible_people": 1,
                "followed_people": 1,
                "encounter_count": 2,
            },
        )
        self.assertEqual(
            sensitivity[("common_180", 30)],
            {
                "cohort_basis": "common_180",
                "window_days": 30,
                "eligible_people": 1,
                "followed_people": 1,
                "encounter_count": 1,
            },
        )
        self.assertEqual(
            sensitivity[("common_180", 90)],
            {
                "cohort_basis": "common_180",
                "window_days": 90,
                "eligible_people": 1,
                "followed_people": 1,
                "encounter_count": 1,
            },
        )
        self.assertEqual(
            sensitivity[("common_180", 180)],
            {
                "cohort_basis": "common_180",
                "window_days": 180,
                "eligible_people": 1,
                "followed_people": 1,
                "encounter_count": 2,
            },
        )


if __name__ == "__main__":
    unittest.main()
