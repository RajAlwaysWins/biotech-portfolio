"""Render the portfolio page and SVG figures from the aggregate CSV files."""
import csv
from html import escape
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent
STAGE_LABELS = {
    "source_persons": "People in source",
    "indexed": "First recorded type 2 diabetes",
    "baseline_365": "365 days of baseline coverage",
    "eligible_90": "Full 90-day observation",
    "followed_90": "At least one visit by day 90",
}
FLOW_LABELS = (
    "People in source",
    "First recorded T2D",
    "365-day baseline",
    "90-day observation",
    "Visit by day 90",
)
BASIS_LABELS = {
    "window_eligible": "Window eligible",
    "common_180": "Common 180-day cohort",
}


def read_result(name):
    with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def rate(followed, eligible):
    return f"{int(followed) / int(eligible):.1%}" if int(eligible) else "—"


def table_row(label, *values):
    header = f'<th scope="row">{escape(str(label))}</th>'
    cells = "".join(f"<td>{escape(str(value))}</td>" for value in values)
    return f"<tr>{header}{cells}</tr>"


def write_svg(name, height, title, description, content):
    markup = f"""<svg xmlns="http://www.w3.org/2000/svg" width="320" height="{height}"
  viewBox="0 0 320 {height}" role="img" aria-labelledby="title desc">
  <title id="title">{escape(title)}</title>
  <desc id="desc">{escape(description)}</desc>
  <rect width="320" height="{height}" rx="14" fill="#f0f6f3"/>
  <g font-family="system-ui, sans-serif" fill="#132e2b">
    {content}
  </g>
</svg>
"""
    (ROOT / "assets" / f"{name}.svg").write_text(markup, encoding="utf-8")


def draw_flow(stages):
    description = ". ".join(f"{label}: {count}" for label, count in stages)
    elements = []
    for step, (label, (_, count)) in enumerate(zip(FLOW_LABELS, stages, strict=True)):
        y = 12 + 66 * step
        accent = step == len(stages) - 1
        background, foreground = ("#123d36", "#fff") if accent else ("#fff", "#132e2b")
        if step:
            elements.append(f'<path d="M160 {y - 16}v12m-4 -4 4 4 4 -4" '
                            'fill="none" stroke="#496b62" stroke-width="2"/>')
        elements.extend([
            f'<rect x="12" y="{y}" width="296" height="53" rx="8" fill="{background}"/>',
            f'<text x="24" y="{y + 33}" font-size="18" fill="{foreground}">{label}</text>',
            f'<text x="294" y="{y + 34}" font-size="22" font-weight="700" '
            f'text-anchor="end" fill="{foreground}">{count:,}</text>',
        ])
    write_svg("cohort-flow", 344, "90-day cohort flow", description, "\n    ".join(elements))


def draw_sensitivity(rows):
    descriptions = []
    elements = []
    for step, row in enumerate(rows):
        window = int(row["window_days"])
        eligible, followed = int(row["eligible_people"]), int(row["followed_people"])
        label = f"{followed} of {eligible}" if eligible else "No eligible people"
        descriptions.append(f"{window} days: {label}")
        y = 31 + 69 * step
        elements.extend([
            f'<text x="16" y="{y}" font-size="18">{window} days</text>',
            f'<text x="304" y="{y}" font-size="18" font-weight="700" text-anchor="end">{label}</text>',
        ])
        if eligible:
            elements.extend([
                f'<rect x="16" y="{y + 10}" width="288" height="12" rx="4" fill="#d5e4dd"/>',
                f'<rect x="16" y="{y + 10}" width="{288 * followed / eligible:.2f}" '
                'height="12" rx="4" fill="#225d4d"/>',
            ])
    description = ". ".join(descriptions)
    write_svg("window-sensitivity", 220, "People with a recorded visit in the common cohort",
              description, "\n    ".join(elements))


def count_label(count, singular, plural):
    return f"{count or 'no'} {singular if count == 1 else plural}"


def describe_windows(sensitivity, common):
    changing = [row for row in sensitivity if row["cohort_basis"] == "window_eligible"]
    denominators_match = all(
        fixed["eligible_people"] == current["eligible_people"]
        for fixed, current in zip(common, changing, strict=True)
    )
    if not int(common[0]["eligible_people"]):
        return "<p>No one qualified for the common 180-day cohort.</p>"
    basis = (
        "The same people qualified at every window, so the two cohort definitions agree."
        if denominators_match
        else "The eligibility rule changes the denominator across windows. "
             "The common cohort holds membership fixed."
    )
    early_day, mid_day, late_day = (int(row["window_days"]) for row in common)
    early_people, mid_people, late_people = (int(row["followed_people"]) for row in common)
    early_visits, mid_visits, late_visits = (int(row["encounter_count"]) for row in common)
    verb = "was" if early_visits == 1 else "were"
    return (
        f"<p>{basis}</p>"
        f"<p>In the common cohort, {count_label(early_people, 'person', 'people')} "
        f"had a visit by day {early_day}. From days {early_day + 1}–{mid_day}, "
        f"{count_label(mid_people - early_people, 'additional person', 'additional people')} "
        f"had a first follow-up visit. From days {mid_day + 1}–{late_day}, "
        f"{count_label(late_people - mid_people, 'additional person', 'additional people')} did.</p>"
        f"<p>There {verb} {count_label(early_visits, 'distinct encounter', 'distinct encounters')} "
        f"by day {early_day}. Later windows added "
        f"{count_label(mid_visits - early_visits, 'encounter', 'encounters')} "
        f"by day {mid_day} and "
        f"{count_label(late_visits - mid_visits, 'encounter', 'encounters')} by day {late_day}.</p>"
    )


def main():
    attrition = read_result("attrition")
    sensitivity = read_result("sensitivity")
    stages = [(STAGE_LABELS[row["stage"]], int(row["people"])) for row in attrition]
    common = [row for row in sensitivity if row["cohort_basis"] == "common_180"]
    primary = next(row for row in sensitivity
                   if row["cohort_basis"] == "window_eligible" and row["window_days"] == "90")
    draw_flow(stages)
    draw_sensitivity(common)
    template = Template((ROOT / "page_template.html").read_text(encoding="utf-8"))
    eligible, followed = int(primary["eligible_people"]), int(primary["followed_people"])
    common_eligible = int(common[0]["eligible_people"])
    eligible_label = "person" if eligible == 1 else "people"
    page = template.substitute(
        source_summary=f"{stages[0][1]:,} synthetic New Jersey records from OHDSI Tutorial-ETL · OMOP 5.4",
        primary_result=f"{followed} of {eligible}" if eligible else "No eligible people",
        primary_context=(
            f"eligible {eligible_label} had at least one recorded visit on days 1–90 "
            f"after their first recorded type 2 diabetes diagnosis ({rate(followed, eligible)})."
            if eligible else "The synthetic cohort had no people with qualifying 90-day observation."
        ),
        chart_caption=(
            "People with a recorded visit in the common 180-day cohort."
            if common_eligible else "No eligible people in the common 180-day cohort."
        ),
        attrition_rows="\n              ".join(table_row(label, f"{count:,}") for label, count in stages),
        sensitivity_rows="\n          ".join(
            table_row(f'{row["window_days"]} days · {BASIS_LABELS[row["cohort_basis"]]}',
                      row["eligible_people"], row["followed_people"], row["encounter_count"],
                      rate(row["followed_people"], row["eligible_people"]))
            for row in sensitivity
        ),
        findings=describe_windows(sensitivity, common),
        source_links="""
          <ul>
            <li><a href="https://github.com/OHDSI/Tutorial-ETL/tree/360e8d492a54226ce34d86e3df33d5e3f6ba09b0/data">Pinned OHDSI tutorial data</a></li>
            <li><a href="https://ohdsi.github.io/CommonDataModel/cdm54.html">OHDSI OMOP CDM 5.4 reference</a></li>
            <li><a href="https://ohdsi.github.io/CommonDataModel/faq">OHDSI terminology and observation guidance</a></li>
            <li><a href="https://duckdb.org/2026/03/09/announcing-duckdb-150">DuckDB 1.5.0 release</a></li>
          </ul>
        """,
    )
    (ROOT / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
