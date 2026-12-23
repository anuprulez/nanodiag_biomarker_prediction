"""Compare BC discovery rankings at equal numbers of TCGA-BRCA measurable sites."""

import argparse
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from post_evaluation_support.publication import STYLE

COHORT = "TCGA-BRCA"
INTERNAL = "Internal_delta_beta_BC_minus_healthy"
EXTERNAL = "Delta_beta_BC_minus_healthy"
STEM = f"NIAPU_vs_PNA_top_k_measurable_{COHORT}"
METHODS = {"NIAPU alone": ("NIAPU", "#0072B2"), "PNA prioritised": ("PNA", "#B01878")}
MARKERS = {"NIAPU": "o", "PNA": "D"}
INK, MUTED = "#172331", "#374856"


AGGREGATIONS = {"mean": "mean", "max": "maximum", "median": "median"}


def rankings(group, aggregation="mean"):
    stem = STEM if aggregation == "mean" else f"{STEM}_{aggregation}"
    data = group / "data"
    dataset = group.parents[1]
    pre = dataset / "preprocessed"
    samples = pd.read_table(data / f"external_samples_{COHORT}.tsv")
    if (
        set(samples.series) != {COHORT}
        or not samples.sample_id.is_unique
        or samples.label.value_counts().to_dict() != {1: 785, 0: 98}
    ):
        raise ValueError("Unexpected TCGA-BRCA sample set")
    table = pd.read_table(data / f"bc_seeds_niapu_pna_top_k_{COHORT}.tsv")
    columns = [
        EXTERNAL,
        "External_p_value",
        "External_FDR",
        "External_testable",
        "Healthy_TCGA-BRCA_n",
        "BC_TCGA-BRCA_n",
    ]
    reference = pd.read_table(
        data / f"external_cpg_statistics_{COHORT}.tsv.gz", usecols=["CpG_ID", *columns]
    ).set_index("CpG_ID", verify_integrity=True)
    nodes = pd.read_csv(
        pre / "out_gene_rankings_bc_test.csv",
        sep=r"\s+",
        header=None,
        names=["node", "score", "label"],
    )
    manifest = pd.read_csv(pre / "node_split_manifest_bc.csv")
    if not nodes.node.is_unique or set(nodes.node) != set(
        manifest.loc[manifest.split.eq("test"), "feature_name"]
    ):
        raise ValueError("NIAPU test split mismatch")
    positive = nodes.loc[nodes.label.eq(2)].copy()
    positive["CpG_ID"] = positive.node.str.split("_").str[0]
    scores = positive.groupby("CpG_ID").score.max()
    suffix = dataset.name.removeprefix("data_")
    runs = []
    for i in range(1, 6):
        path = (
            group.parent
            / f"evaluation/run{i}/likely_positive_all_predictions_PNA_{suffix}.tsv"
        )
        calls = pd.read_table(
            path, usecols=["CpG_ID", "pred_labels", "pred_probs", "prediction_group"]
        )
        calls = calls[
            calls.pred_labels.eq(2) & calls.prediction_group.eq("likely_positive")
        ]
        runs.append(calls.groupby("CpG_ID").pred_probs.max())
    per_run = pd.concat(
        runs, axis=1, join="inner", keys=[f"run{i}" for i in range(1, 6)]
    )
    pna = per_run.mean(axis=1)
    result = {}
    for label, (method, _) in METHODS.items():
        rows = (
            table.loc[table.group.eq(label)]
            .sort_values(["ranking_score", "CpG_ID"], ascending=[False, True])
            .copy()
        )
        expected = scores if method == "NIAPU" else pna
        if (
            not rows.CpG_ID.is_unique
            or set(expected.index) != set(rows.CpG_ID)
            or rows.k.tolist() != list(range(1, len(rows) + 1))
        ):
            raise ValueError(f"{method} membership or rank mismatch")
        np.testing.assert_allclose(expected.loc[rows.CpG_ID], rows.ranking_score)
        source = reference.reindex(rows.CpG_ID)
        for key in columns:
            np.testing.assert_allclose(
                source[key].to_numpy(float), rows[key].to_numpy(float), equal_nan=True
            )
        measured = source["Healthy_TCGA-BRCA_n"].gt(0) & source["BC_TCGA-BRCA_n"].gt(0)
        np.testing.assert_array_equal(measured, rows.measured)
        if aggregation != "mean" and method == "PNA":
            rows = rows.join(per_run, on="CpG_ID")
            rows["mean_probability"] = rows.ranking_score
            rows["mean_rank"] = rows.k
            rows["ranking_score"] = rows.CpG_ID.map(per_run.agg(aggregation, axis=1))
            rows["ranking_method"] = (
                f"{AGGREGATIONS[aggregation].capitalize()} class-2 probability across five runs"
            )
            rows = rows.sort_values(
                ["ranking_score", "CpG_ID"], ascending=[False, True]
            )
            rows["k"] = np.arange(1, len(rows) + 1)
            rows = rows.drop(columns=rows.filter(regex="^cumulative_").columns)
            rows.to_csv(data / f"{stem}_all_PNA.tsv", sep="\t", index=False)
        rows = rows.loc[rows.measured].copy()
        rows["measurable_rank"] = np.arange(1, len(rows) + 1)
        result[method] = rows
    positive.merge(
        table.loc[
            table.group.eq("NIAPU alone"), ["CpG_ID", "k", "measured", "ranking_score"]
        ],
        on="CpG_ID",
        validate="many_to_one",
    ).to_csv(data / f"{stem}_NIAPU_nodes.tsv", sep="\t", index=False)
    return result


@plt.rc_context({**STYLE, "text.color": INK, "axes.labelcolor": INK})
def render(group, aggregation="mean"):
    stem = STEM if aggregation == "mean" else f"{STEM}_{aggregation}"
    ranked = rankings(group, aggregation)
    limit = min(map(len, ranked.values()))
    if not limit:
        raise ValueError("No common ranking range")
    ks = [k for k in (20, 50, 100, 150, 200) if k < limit] + [limit]
    records = []
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.15, top=0.675, wspace=0.22)
    fig.text(
        0.5,
        0.94,
        "Breast cancer external methylation support by measurable CpG rank · TCGA-BRCA",
        ha="center",
        fontsize=18,
        fontweight="normal",
    )
    fig.text(
        0.5,
        0.875,
        (
            f"PNA ranked by {AGGREGATIONS[aggregation]} probability across five runs   ·   "
            if aggregation != "mean"
            else ""
        )
        + "P < 0.01   ·   FDR < 0.01   ·   Concordant nonzero effects",
        ha="center",
        fontsize=13,
        color=MUTED,
    )
    fig.add_artist(
        Line2D(
            [0.04, 0.98],
            [0.835, 0.835],
            transform=fig.transFigure,
            color="#CBD6DE",
            lw=0.8,
        )
    )
    for letter, cut, ax in zip("ABC", (0.1, 0.2, 0.3), axes):
        counts = {"K": np.arange(1, limit + 1)}
        for method, color in METHODS.values():
            r = ranked[method]
            passed = (
                r[EXTERNAL].abs().ge(cut)
                & r.External_p_value.lt(0.01)
                & r.External_FDR.lt(0.01)
                & r.External_testable.eq(True)
                & (r[INTERNAL] * r[EXTERNAL]).gt(0)
            )
            r[f"pass_{cut:.2f}"] = passed
            vals = passed.cumsum().to_numpy()[:limit]
            counts[method] = vals
            ax.step(
                np.arange(limit + 1),
                np.r_[0, vals],
                where="post",
                color=color,
                lw=2,
                label=method,
            )
            ax.scatter(
                ks,
                vals[np.array(ks) - 1],
                s=75 if method == "NIAPU" else 32,
                marker=MARKERS[method],
                color=color,
                edgecolor="white",
                linewidth=0.65,
                zorder=4,
                clip_on=False,
            )
        df = pd.DataFrame(counts)
        records.append(
            df.rename(columns={"K": "k"}).assign(absolute_delta_beta_threshold=cut)
        )
        ax.set_title(
            f"{letter}    External |Δβ| ≥ {cut:.2f}",
            fontsize=15,
            fontweight="normal",
            pad=12,
        )
        ax.set_xlim(0, limit)
        ax.set_ylim(0, max(1, df[["NIAPU", "PNA"]].max().max()) * 1.1)
        ax.set_xticks([0, *ks])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_xlabel("Top K measurable CpGs", labelpad=9)
        ax.grid(axis="y", color="#CBD6DE", lw=0.7, alpha=0.7)
        ax.spines[["left", "bottom"]].set_color("#99aab6")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cumulative passing CpGs")
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=MARKERS[m], lw=2, ms=7, label=m)
            for m, c in METHODS.values()
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.785),
        ncol=2,
        frameon=False,
        fontsize=13,
    )
    all_k = pd.concat(records)[["absolute_delta_beta_threshold", "k", "NIAPU", "PNA"]]
    all_k.to_csv(group / "data" / f"{stem}.tsv", sep="\t", index=False)
    all_k[all_k.k.isin(ks)].to_csv(
        group / "data" / f"{stem}_selected.tsv", sep="\t", index=False
    )
    pd.concat(ranked.values()).to_csv(
        group / "data" / f"{stem}_sites.tsv", sep="\t", index=False
    )
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(group / "plots" / f"{stem}.{ext}", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--aggregation", choices=list(AGGREGATIONS), default="mean")
    args = parser.parse_args()
    render(args.folder.resolve() / "generated/consensus_delta_beta", args.aggregation)
