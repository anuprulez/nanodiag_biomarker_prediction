"""Compare cumulative support at equal numbers of measured discovery-ranked CpGs."""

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

from aml_figure_style import NIAPU, PNA, MARKERS, INK, MUTED

METHODS = {"NIAPU alone": ("NIAPU", NIAPU), "PNA prioritised": ("PNA", PNA)}
STEM = "NIAPU_vs_PNA_top_k_measurable_GSE124413"
INTERNAL = "Internal_delta_beta_AML_minus_healthy"
EXTERNAL = "Delta_beta_AML_minus_healthy"


def rankings(group, accession="GSE124413"):
    stem = f"NIAPU_vs_PNA_top_k_measurable_{accession}"
    table = pd.read_table(group / f"data/aml_seeds_niapu_pna_top_k_{accession}.tsv")
    pre = (group.parents[1] if group.parent.name == "generated" else group.parents[2]) / "preprocessed"
    nodes = pd.read_csv(
        pre / "out_gene_rankings_aml_test.csv", sep=r"\s+", header=None, names=["node", "score", "label"]
    )
    test = pd.read_csv(pre / "node_split_manifest_aml.csv")
    if (
        not nodes.node.is_unique
        or not nodes.node.isin(test.loc[test.split.eq("test"), "feature_name"]).all()
    ):
        raise ValueError("NIAPU ranking contains duplicate or non-test nodes")
    positive = nodes[nodes.label.eq(2)].copy()
    positive["CpG_ID"] = positive.node.str.split("_", n=1).str[0]
    scores = positive.groupby("CpG_ID").score.max()
    result = {}
    for label, (method, _) in METHODS.items():
        rows = (
            table[table.group.eq(label)]
            .sort_values(["ranking_score", "CpG_ID"], ascending=[False, True])
            .copy()
        )
        if not rows.CpG_ID.is_unique or rows.k.tolist() != list(range(1, len(rows) + 1)):
            raise ValueError(f"Inconsistent ranking for {method}")
        if method == "NIAPU":
            if set(scores.index) != set(rows.CpG_ID):
                raise ValueError("NIAPU membership mismatch")
            np.testing.assert_allclose(scores.loc[rows.CpG_ID], rows.ranking_score)
            positive.merge(
                rows[["CpG_ID", "k", "measured", "ranking_score"]], on="CpG_ID", validate="many_to_one"
            ).to_csv(group / "data" / f"{stem}_NIAPU_nodes.tsv", sep="\t", index=False)
        elif not rows.n_runs.eq(5).all():
            raise ValueError("Expected five-run PNA intersection")
        measured = rows[f"Healthy_{accession}_n"].gt(0) & rows[f"AML_{accession}_n"].gt(0)
        np.testing.assert_array_equal(measured, rows.measured)
        rows = rows[measured].copy()
        rows["measurable_rank"] = np.arange(1, len(rows) + 1)
        result[method] = rows
    return result, len(positive), len(scores)


@plt.rc_context({**STYLE, "text.color": INK, "axes.labelcolor": INK})
def render(group, accession="GSE124413"):
    stem = f"NIAPU_vs_PNA_top_k_measurable_{accession}"
    ranked, n_nodes, n_unique = rankings(group, accession)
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
        f"AML external methylation support by measurable CpG rank · {accession}",
        ha="center",
        fontsize=18,
        fontweight="normal",
    )
    fig.text(
        0.5,
        0.875,
        "P < 0.01   ·   FDR < 0.01   ·   Concordant nonzero effects",
        ha="center",
        fontsize=13,
        color=MUTED,
    )
    fig.add_artist(
        Line2D([0.04, 0.98], [0.835, 0.835], transform=fig.transFigure, color="#CBD6DE", lw=0.8)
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
            ax.step(np.arange(limit + 1), np.r_[0, vals], where="post", color=color, lw=2, label=method)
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
        records.append(df.rename(columns={"K": "k"}).assign(absolute_delta_beta_threshold=cut))
        ax.set_title(f"{letter}    External |Δβ| ≥ {cut:.2f}", fontsize=15, fontweight="normal", pad=12)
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
            Line2D([], [], color=c, marker=MARKERS[m], lw=2, ms=7, label=m) for m, c in METHODS.values()
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.785),
        ncol=2,
        frameon=False,
        fontsize=13,
    )
    all_k = pd.concat(records)[["absolute_delta_beta_threshold", "k", "NIAPU", "PNA"]]
    all_k.to_csv(group / "data" / f"{stem}.tsv", sep="\t", index=False)
    all_k[all_k.k.isin(ks)].to_csv(group / "data" / f"{stem}_selected.tsv", sep="\t", index=False)
    pd.concat(ranked.values()).to_csv(group / "data" / f"{stem}_sites.tsv", sep="\t", index=False)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(group / "plots" / f"{stem}.{ext}", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    render(parser.parse_args().folder / "generated/consensus_delta_beta")
