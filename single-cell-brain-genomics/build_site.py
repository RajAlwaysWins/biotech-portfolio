"""Regenerate the static report and its figures from aggregate benchmark metrics."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import re
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

MODEL_NAMES = {
    "nearest_centroid": "Nearest centroid",
    "logistic_regression": "Logistic regression",
    "mapmycells_whb": "MapMyCells + label crosswalk",
}
REGION_NAMES = {
    "DLPFC": "dorsolateral prefrontal cortex (DLPFC)",
    "DFC": "dorsolateral prefrontal cortex (DFC, BA9)",
    "MTG": "middle temporal gyrus (MTG)",
    "V1C": "primary visual cortex (V1C)",
    "MEC": "medial entorhinal cortex (MEC)",
}
COLORS = ("#0f5c56", "#8a3f1d", "#414b79")
SOURCE_LINKS = {
    "SEA-AD 2026 study preprint": "https://doi.org/10.64898/2026.07.01.734821",
    "Allen companion repository for the 2026 release": "https://github.com/AllenInstitute/SEA-AD_Multiregion_2026",
    "Allen release notes": "https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/Changelog.html",
    "SEA-AD dataset and CC BY-NC 4.0 notice": "https://alleninstitute.github.io/abc_atlas_access/descriptions/SEA-AD-Multiregion-10X.html",
    "Siletti et al., Whole Human Brain": "https://pubmed.ncbi.nlm.nih.gov/37824663/",
    "Allen MapMyCells reference documentation": "https://github.com/AllenInstitute/cell_type_mapper/blob/main/docs/input_data_files/running_online_taxonomies_locally.md",
    "Allen terms of use": "https://alleninstitute.org/legal/terms-of-use",
    "Allen citation policy": "https://alleninstitute.org/legal/citation-policy/",
}


def direction(result):
    return f"{result['source_region']} → {result['target_region']}"


def percent(value):
    return f"{value:.1%}"


def table_row(heading, context, *cells):
    values = "".join(f"<td>{escape(str(cell))}</td>" for cell in cells)
    return (
        f'<tr><th scope="row">{escape(heading)} '
        f'<span class="row-context">{escape(context)}</span></th>{values}</tr>'
    )


def save_figures(data, path):
    path.mkdir(parents=True, exist_ok=True)
    results = data["results"]
    directions = list(dict.fromkeys(map(direction, results)))
    models = list(dict.fromkeys(result["model"] for result in results))
    plt.rcParams.update({
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#9a9589",
        "axes.labelcolor": "#1b2430",
        "text.color": "#1b2430",
        "xtick.color": "#3d4a5c",
        "ytick.color": "#3d4a5c",
        "font.size": 12,
    })
    fig, axes = plt.subplots(len(directions), 1, figsize=(7.1, 5.1), sharex=True, layout="constrained")
    for ax, transfer in zip(axes, directions, strict=True):
        subset = [result for result in results if direction(result) == transfer]
        for index, result in enumerate(subset):
            values = [row["macro_f1"] for row in result["per_donor"]]
            y = np.arange(len(values)) % 5 - 2
            ax.scatter(values, index + y * 0.045, color=COLORS[index], alpha=0.62, s=23, linewidths=0)
            ax.scatter(median(values), index, color="#1b2430", edgecolors="#fffdf8", marker="D", s=52, zorder=3)
        ax.set_yticks(range(len(models)), [MODEL_NAMES[m].replace(" + label crosswalk", "") for m in models])
        ax.invert_yaxis()
        ax.set_ylim(len(models) - 0.52, -0.48)
        ax.set_title(transfer, loc="left", fontweight="bold")
        ax.grid(axis="x", color="#ded9d0")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlim(0, 1.01)
    axes[-1].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[-1].set_xlabel("Macro F1 across labels present in each donor")
    fig.savefig(path / "donor-spread.png", dpi=170, facecolor="#fffdf8")
    plt.close(fig)

    labels = data["data"]["labels"]
    for panel, transfer in enumerate(directions, start=1):
        fig, ax = plt.subplots(figsize=(5.3, max(4.8, 0.27 * len(labels))), layout="constrained")
        subset = [result for result in results if direction(result) == transfer]
        for index, result in enumerate(subset):
            rows = {row["label"]: row for row in result["aggregate"]["per_class"]}
            values = [rows[label]["recall"] if rows[label]["support"] else np.nan for label in labels]
            ax.scatter(values, np.arange(len(labels)) + (index - (len(models) - 1) / 2) * 0.19,
                       color=COLORS[index], marker=("o", "s", "^")[index], s=29,
                       label=MODEL_NAMES[result["model"]].replace(" + label crosswalk", ""))
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#ded9d0")
        ax.grid(axis="y", color="#f0ebe2")
        ax.set_axisbelow(True)
        ax.set_title(f"{transfer} subclass recall", loc="left", fontweight="bold")
        ax.invert_yaxis()
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.055), ncols=len(models), frameon=False,
                  fontsize=9, columnspacing=0.8, handletextpad=0.1)
        fig.savefig(path / f"class-recall-{panel}.png", dpi=170, facecolor="#fffdf8")
        plt.close(fig)


def top_errors(result, limit=3):
    stats = result["aggregate"]
    labels = stats["labels"]
    pairs = [
        (count, labels[true], labels[pred])
        for true, row in enumerate(stats["confusion_matrix"])
        for pred, count in enumerate(row)
        if true != pred and count
    ]
    return sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2]))[:limit]


def render(data, provenance, template):
    results = data["results"]
    cohort = data["data"]
    if cohort["sha256"] != provenance["output"]["sha256"]:
        raise ValueError("Metrics and provenance refer to different bounded H5AD files.")
    region_a, region_b = [REGION_NAMES.get(region, region) for region in cohort["regions"]]
    models = set(data["models"])
    has_mapper = "mapmycells_whb" in models
    methods = (
        "<p>For each transfer direction, both baselines normalize each nucleus to 10,000 counts and apply "
        "log1p. For each held-out fold, the source training cells determine the 2,000 highest-variance "
        "genes and the scaling and principal components used to compress those measurements. The test "
        "nuclei go through that same fitted transformation. Nearest centroid assigns the label with "
        "the closest class mean in that space. Multinomial logistic regression learns how the same "
        "components distinguish the classes.</p>"
    )
    if has_mapper:
        methods += (
            "<p>Local MapMyCells assigns Whole Human Brain clusters using a frozen reference. "
            "In each fold, source training labels translate those assignments to SEA-AD subclasses. "
            "When a cluster has too few training examples, the lookup backs off to its parent "
            "and then to the most common training subclass. The public reference and evaluation "
            "donor rosters have no IDs in common.</p>"
        )
    methods += (
        "<p>Balanced accuracy averages recall across subclasses with target support. "
        "Donor-level macro F1 averages over subclasses observed for that donor. "
        "The reported class support counts held-out nuclei.</p>"
        "<p>The aggregate metrics retain full confusion counts, fold audits, and the donor IDs "
        "behind the numbered rows on this page.</p>"
    )
    decision = [("Nuclei", f"{cohort['n_cells']:,}", "Across both sampled regions"),
                ("Donors", str(cohort["n_donors"]), f"{data['n_folds']} held-out folds"),
                ("Atlas subclasses", str(len(cohort["labels"])), "Across the two regions")]
    cards = "".join(
        '<article class="metric-card">'
        f'<p class="metric-label">{label}</p><p class="metric-value">{value}</p>'
        f'<p class="metric-note">{note}</p></article>' for label, value, note in decision
    )
    results_rows = []
    class_rows = []
    donor_rows = []
    error_blocks = []
    logistic_errors = []
    donor_alias = {donor: f"Donor {i:02}" for i, donor in enumerate(
        sorted({row["donor"] for result in results for row in result["per_donor"]}), start=1
    )}
    for result in results:
        transfer = direction(result)
        method = MODEL_NAMES[result["model"]]
        stats = result["aggregate"]
        results_rows.append(table_row(
            method, transfer, f"{stats['n_test']:,}", percent(stats["accuracy"]),
            percent(stats["macro_f1"]), percent(stats["macro_recall"]),
        ))
        class_rows.extend(table_row(
            row["label"], f"{method} · {transfer}", f"{row['support']:,}",
            percent(row["recall"]) if row["support"] else "—",
            percent(row["precision"]) if row["predicted_support"] else "—",
        ) for row in stats["per_class"])
        donor_rows.extend(table_row(
            donor_alias[row["donor"]], f"{method} · {transfer}", row["fold"] + 1, f"{row['n_test']:,}",
            percent(row["accuracy"]), percent(row["macro_f1"]),
        ) for row in result["per_donor"])
        pairs = top_errors(result)
        if result["model"] == "logistic_regression" and pairs:
            count, true, predicted = pairs[0]
            support = sum(stats["confusion_matrix"][stats["labels"].index(true)])
            logistic_errors.append((count, support, result["target_region"], true, predicted))
        summary = ", ".join(f"{escape(true)} → {escape(pred)} ({count:,})" for count, true, pred in pairs)
        error_blocks.append(f"<li><strong>{escape(transfer)} · {escape(method)}</strong><br>{summary or 'No off-diagonal errors'}</li>")

    error_example = ""
    if logistic_errors:
        count, support, target, true, predicted = max(logistic_errors)
        error_example = (
            f"<p>In the held-out {escape(target)} sample, the atlas labeled {support:,} nuclei "
            f"as {escape(true)}. Logistic regression assigned {count:,} of them to "
            f"{escape(predicted)}. That is an example of a subclass-level error hidden by the overall score.</p>"
        )

    figures = (
        '<figure class="donor-figure"><img src="figures/donor-spread.png" width="1207" height="867" loading="lazy" '
        'alt="Donor macro F1 by transfer direction and method. The donor table gives the underlying scores.">'
        '<figcaption>Each dot represents a donor. Diamonds show donor medians.'
        '<p class="figure-links"><a href="figures/donor-spread.png">Full-size donor plot</a> · '
        '<a href="#donors">Donor results table</a></p></figcaption></figure>'
    )
    for panel, transfer in enumerate(dict.fromkeys(map(direction, results)), start=1):
        figures += (
            f'<figure><img src="figures/class-recall-{panel}.png" loading="lazy" '
            f'alt="{escape(transfer)} recall by subclass and method. Exact values appear in the class table.">'
            '<figcaption>Missing marks indicate zero target support for that subclass.'
            f'<p class="figure-links"><a href="figures/class-recall-{panel}.png">'
            f'Full-size recall plot for {escape(transfer)}</a> · '
            '<a href="#classes">Subclass results table</a></p></figcaption></figure>'
        )
    limitations = (
        "<p>The atlas assigned its subclass labels across the wider cohort. Agreement measures "
        "how well these methods recover those labels under donor holdout within SEA-AD. "
        "Swapping regions changes the mix of nuclei available for training and the mix being scored, "
        "so the score gap cannot isolate an effect of brain region. "
        "Performance on other regions, protocols, and independently annotated cohorts remains open.</p>"
    )
    severe = provenance.get("metadata_verification", {}).get("severely_affected_aggregate", {})
    severe_count = severe.get("n_selected_donors_flagged_in_source_objects")
    cap = int(provenance["selection"]["subclass_cap"])
    severity = f", {severe_count} flagged as severely affected by SEA-AD," if severe_count is not None else ""
    if has_mapper:
        limitations += (
            "<p>The SEA-AD MapMyCells references include data from this cohort and were excluded. "
            "The Whole Human Brain reference uses different evaluation donors, but its source study "
            "shares neurotypical tissue with the atlas lineage that informed the SEA-AD labels. "
            "It also uses a different taxonomy. Its comparison includes errors from both "
            "reference mapping and subclass translation. The scores compare these specific pipelines "
            "on SEA-AD labels. Overall mapper quality would require additional references and tasks.</p>"
        )
    file_links = (
        '<li><a href="metrics.json" download>Aggregate results and fold audit (JSON)</a></li>'
        '<li><a href="provenance.json" download>Dataset provenance (JSON)</a></li>'
    )
    release = provenance["dataset"]["release"]
    logistic = [result for result in results if result["model"] == "logistic_regression"]
    score_summary = " and ".join(
        f"{percent(result['aggregate']['macro_f1'])} for {escape(direction(result))}"
        for result in logistic
    )
    tokens = {
        "PAGE_TITLE": "Cell labels across the human cortex",
        "META_DESCRIPTION": "A donor-disjoint benchmark of human brain cell-label transfer across two SEA-AD regions.",
        "TITLE_SUBTEXT": "<p>Brain cells have distinctive patterns of gene activity. Measuring RNA inside individual "
                         "cell nuclei gives us a count of how much RNA was detected for each gene. A brain "
                         "atlas uses patterns in those counts to give similar cells labels.</p>"
                         f"<p>I asked whether a model trained on atlas labels from the {escape(region_a)} "
                         f"could recover labels in the {escape(region_b)}, and vice versa. "
                         "Each time I scored a donor, the model had learned from other people only.</p>"
                         f"<p>Logistic regression matched published atlas labels with "
                         f"<strong>{score_summary}</strong> on macro F1, which gives each tested subclass equal weight.</p>"
                         f"<p>I selected {cohort['n_donors']} donors{severity} using the smallest paired files. "
                         f"I used the published labels to keep up to {cap} nuclei per subclass in each "
                         "donor and region. The cap changes how common each subclass is in the test sample, so the scores describe this deliberately selected set.</p>",
        "METRIC_CARDS": cards,
        "RESULTS_ROWS": "\n".join(results_rows),
        "FIGURES": figures,
        "CLASS_ROWS": "\n".join(class_rows),
        "DONOR_ROWS": "\n".join(donor_rows),
        "ERRORS": error_example
                  + "<p>The three largest off-diagonal counts for each comparison are shown as published → predicted.</p>"
                  "<ul>" + "\n".join(error_blocks) + "</ul>",
        "METHOD_TEXT": f"<p>Data come from the {escape(release)} SEA-AD Multiregion release. "
                       f"The bounded AnnData contains {cohort['n_genes']:,} shared genes and "
                       f"{cohort['n_cells']:,} nuclei.</p>" + methods,
        "LIMITATIONS": limitations,
        "SOURCE_LINKS": file_links + "\n".join(
            f'<li><a href="{escape(url)}">{escape(label)}</a></li>' for label, url in SOURCE_LINKS.items()
        ),
    }
    found = set(re.findall(r"\{\{([A-Z_]+)\}\}", template))
    if found != tokens.keys():
        raise ValueError(f"Template token mismatch: {found.symmetric_difference(tokens)}")
    return re.sub(r"\{\{([A-Z_]+)\}\}", lambda match: tokens[match[1]], template)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--provenance", type=Path, default=Path("data/provenance.json"))
    parser.add_argument("--mapper-audit", type=Path, default=Path("data/mapmycells/audit.json"))
    parser.add_argument("--site", type=Path, default=Path("site"))
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text())
    provenance = json.loads(args.provenance.read_text())
    if "mapmycells" in metrics["protocol"]:
        mapper = json.loads(args.mapper_audit.read_text())
        if (
            mapper["bounded_sha256"] != metrics["data"]["sha256"]
            or mapper["assignments_sha256"] != metrics["protocol"]["mapmycells"]["assignments_sha256"]
        ):
            raise ValueError("The mapper audit does not identify the evaluated input and assignments.")
        stats = mapper["mapping_stats"]
        stats.pop("path", None)
        stats["source_matrices"] = [
            "WHB-10Xv3/20240330/" + Path(source).name for source in stats["source_matrices"]
        ]
        provenance["mapmycells"] = mapper
    path = args.site
    page = render(metrics, provenance, (path / "template.html").read_text())
    save_figures(metrics, path / "figures")
    provenance.pop("created_utc", None)
    for source in provenance["source_files"]:
        source.pop("reused_existing", None)
    for sample in provenance["selection"]["input_and_retained_counts"]:
        for field in ("sex", "age_at_death"):
            sample.pop(field, None)
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (path / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (path / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
