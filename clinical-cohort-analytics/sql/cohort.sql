-- Type 2 diabetes follow-up cohort for DuckDB 1.5.
-- Anchor concept 201826, including descendants and the concept itself.
-- Index is the earliest qualifying condition date per person; ties use the
-- smallest condition_occurrence_id. An ineligible index is never replaced.
-- Observation requires one period covering index-365 through index+window.
-- Visits count on day 1 through day W, distinct visit_occurrence_id per person.
-- Input dates use the OMOP DATE type. The CSV loader parses YYYYMMDD.

CREATE OR REPLACE VIEW index_cohort AS
WITH t2d_concepts AS (
    SELECT descendant_concept_id AS concept_id
    FROM concept_ancestor
    WHERE ancestor_concept_id = 201826
    UNION
    SELECT 201826
),
qualifying AS (
    SELECT
        c.person_id,
        c.condition_start_date AS index_date,
        c.condition_occurrence_id
    FROM condition_occurrence AS c
    INNER JOIN person AS p
        ON p.person_id = c.person_id
    INNER JOIN t2d_concepts AS t
        ON c.condition_concept_id = t.concept_id
    WHERE c.condition_start_date IS NOT NULL
),
ranked AS (
    SELECT
        person_id,
        index_date,
        condition_occurrence_id,
        ROW_NUMBER() OVER (
            PARTITION BY person_id
            ORDER BY index_date, condition_occurrence_id
        ) AS rn
    FROM qualifying
)
SELECT
    person_id,
    index_date,
    condition_occurrence_id AS index_condition_occurrence_id
FROM ranked
WHERE rn = 1;

CREATE OR REPLACE VIEW cohort_followup AS
WITH windows AS (
    SELECT window_days
    FROM (VALUES (30), (90), (180)) AS w(window_days)
),
eligible AS (
    SELECT
        i.person_id,
        i.index_date,
        w.window_days
    FROM index_cohort AS i
    CROSS JOIN windows AS w
    WHERE EXISTS (
        SELECT 1
        FROM observation_period AS op
        WHERE op.person_id = i.person_id
          AND op.observation_period_start_date
              <= i.index_date - INTERVAL 365 DAY
          AND op.observation_period_end_date
              >= i.index_date + (w.window_days * INTERVAL 1 DAY)
    )
),
window_visits AS (
    SELECT
        e.person_id,
        e.index_date,
        e.window_days,
        COUNT(DISTINCT v.visit_occurrence_id) AS visit_count
    FROM eligible AS e
    LEFT JOIN visit_occurrence AS v
        ON v.person_id = e.person_id
       AND v.visit_start_date > e.index_date
       AND v.visit_start_date
           <= e.index_date + (e.window_days * INTERVAL 1 DAY)
    GROUP BY e.person_id, e.index_date, e.window_days
)
SELECT
    person_id,
    index_date,
    window_days,
    visit_count
FROM window_visits;

CREATE OR REPLACE VIEW attrition AS
WITH source_persons AS (
    SELECT COUNT(DISTINCT person_id) AS people
    FROM person
),
indexed AS (
    SELECT COUNT(*) AS people
    FROM index_cohort
),
baseline_365 AS (
    SELECT COUNT(*) AS people
    FROM index_cohort AS i
    WHERE EXISTS (
        SELECT 1
        FROM observation_period AS op
        WHERE op.person_id = i.person_id
          AND op.observation_period_start_date
              <= i.index_date - INTERVAL 365 DAY
          AND op.observation_period_end_date >= i.index_date
    )
),
eligible_90 AS (
    SELECT COUNT(*) AS people
    FROM cohort_followup
    WHERE window_days = 90
),
followed_90 AS (
    SELECT COUNT(*) AS people
    FROM cohort_followup
    WHERE window_days = 90
      AND visit_count > 0
)
SELECT stage, people
FROM (
    SELECT 1 AS stage_order, 'source_persons' AS stage, people FROM source_persons
    UNION ALL
    SELECT 2, 'indexed', people FROM indexed
    UNION ALL
    SELECT 3, 'baseline_365', people FROM baseline_365
    UNION ALL
    SELECT 4, 'eligible_90', people FROM eligible_90
    UNION ALL
    SELECT 5, 'followed_90', people FROM followed_90
) AS stages
ORDER BY stage_order;

CREATE OR REPLACE VIEW sensitivity AS
WITH windows AS (
    SELECT window_days
    FROM (VALUES (30), (90), (180)) AS w(window_days)
),
bases AS (
    SELECT cohort_basis
    FROM (VALUES ('window_eligible'), ('common_180')) AS b(cohort_basis)
),
grid AS (
    SELECT b.cohort_basis, w.window_days
    FROM bases AS b
    CROSS JOIN windows AS w
),
window_eligible AS (
    SELECT
        'window_eligible' AS cohort_basis,
        window_days,
        COUNT(*) AS eligible_people,
        COUNT(*) FILTER (WHERE visit_count > 0) AS followed_people,
        COALESCE(SUM(visit_count), 0) AS encounter_count
    FROM cohort_followup
    GROUP BY window_days
),
common_180 AS (
    SELECT
        'common_180' AS cohort_basis,
        window_days,
        COUNT(*) AS eligible_people,
        COUNT(*) FILTER (WHERE visit_count > 0) AS followed_people,
        COALESCE(SUM(visit_count), 0) AS encounter_count
    FROM cohort_followup
    WHERE person_id IN (SELECT person_id FROM cohort_followup WHERE window_days = 180)
    GROUP BY window_days
),
combined AS (
    SELECT * FROM window_eligible
    UNION ALL
    SELECT * FROM common_180
)
SELECT
    g.cohort_basis,
    g.window_days,
    COALESCE(c.eligible_people, 0) AS eligible_people,
    COALESCE(c.followed_people, 0) AS followed_people,
    COALESCE(c.encounter_count, 0) AS encounter_count
FROM grid AS g
LEFT JOIN combined AS c
    ON c.cohort_basis = g.cohort_basis
   AND c.window_days = g.window_days
ORDER BY
    CASE g.cohort_basis
        WHEN 'window_eligible' THEN 1
        ELSE 2
    END,
    g.window_days;
