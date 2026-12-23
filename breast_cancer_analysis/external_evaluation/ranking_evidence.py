"""Audit BC CpG rankings against a fixed TCGA-BRCA support rule."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from compare_predictions import internal_statistics
from replication_metrics import INTERNAL, EXTERNAL

ROOT = Path(__file__).resolve().parents[1]
CUTS = (0.1, 0.2, 0.3)
RUNS = [f"run{i}" for i in range(1, 6)]


def build(folder):
    pre = folder / "preprocessed"
    out = folder / "generated"
    data = out / "consensus_delta_beta/data"
    nodes = pd.read_csv(
        pre / "out_gene_rankings_bc_test.csv",
        sep=r"\s+",
        names=["node", "NIAPU", "label"],
    ).set_index("node", verify_integrity=True)
    split = pd.read_csv(pre / "node_split_manifest_bc.csv")
    split["site"] = split.feature_name.str.split("_").str[0]
    assert split.groupby("site").split.nunique().max() == 1
    assert set(nodes.index) == set(split.loc[split.split.eq("test"), "feature_name"])
    nodes["CpG_ID"] = nodes.index.str.split("_").str[0]
    for name in RUNS:
        root = out / "runs" / name / "generated"

        def load(key):
            return np.asarray(
                torch.load(
                    root / "models" / f"{key}_bc_PNA.pt",
                    map_location="cpu",
                    weights_only=False,
                )
            )

        calls = (
            pd.read_table(root / "data/all_test_predictions_PNA.tsv")
            .set_index("test_gene_ids", verify_integrity=True)
            .loc[load("test_ids")]
        )
        probs = load("all_class_pred_probs")
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(probs.max(1), calls.pred_probs, atol=1e-7)
        np.testing.assert_array_equal(probs.argmax(1) + 1, calls.pred_labels)
        np.testing.assert_array_equal(
            nodes.loc[calls.test_gene_names, "label"], calls.labels
        )
        assert (
            set(calls.test_gene_names) == set(nodes.index)
            and calls.test_gene_names.is_unique
        )
        nodes[name] = pd.Series(probs[:, 1].astype(float), index=calls.test_gene_names)
        nodes[name + "_lp"] = pd.Series(
            calls.pred_labels.eq(2).values, index=calls.test_gene_names
        )
    nodes = nodes[~nodes.CpG_ID.isin(split.loc[split.source.eq("seed"), "site"])]
    effects = internal_statistics(
        [pd.DataFrame({"test_gene_names": nodes.index})],
        pre / "combined_pos_neg_signals_bc.csv",
        ROOT / "raw/GSE66695_matrix_processed.txt.gz",
    )
    t = nodes.groupby("CpG_ID").max(numeric_only=True)
    t["PNA"] = t[RUNS].mean(axis=1)
    t["median"] = t[RUNS].median(axis=1)
    t["maximum"] = t[RUNS].max(axis=1)
    t["votes"] = t[[r + "_lp" for r in RUNS]].sum(axis=1)
    t["NIAPU_list"] = nodes.label.eq(2).groupby(nodes.CpG_ID).any()
    t["PNA_list"] = t.votes.eq(5)
    ref = pd.read_table(data / "external_cpg_statistics_TCGA-BRCA.tsv.gz").set_index(
        "CpG_ID", verify_integrity=True
    )
    t = t.join(effects.set_index("CpG_ID")[[INTERNAL]]).join(
        ref[
            [
                EXTERNAL,
                "External_testable",
                "External_p_value",
                "External_FDR",
                "BC_TCGA-BRCA_n",
                "Healthy_TCGA-BRCA_n",
                "Genes",
                "CHR",
                "MAPINFO_hg19",
            ]
        ]
    )
    t["measured"] = t["BC_TCGA-BRCA_n"].gt(0) & t["Healthy_TCGA-BRCA_n"].gt(0)
    for c in CUTS:
        t[f"hit{c}"] = (
            t.External_testable.eq(True)
            & t.External_p_value.lt(0.01)
            & t.External_FDR.lt(0.01)
            & (t[EXTERNAL] * t[INTERNAL]).gt(0)
            & t[EXTERNAL].abs().ge(c)
        )
    old = pd.read_table(data / "bc_seeds_niapu_pna_top_k_TCGA-BRCA.tsv")
    for key, label in [("NIAPU", "NIAPU alone"), ("PNA", "PNA prioritised")]:
        x = old.loc[old.group.eq(label)].set_index("CpG_ID")
        assert set(x.index) == set(t.index[t[key + "_list"]])
        np.testing.assert_allclose(t.loc[x.index, key], x.ranking_score, atol=1e-7)
        np.testing.assert_array_equal(t.loc[x.index, "hit0.2"], x.within_criterion)
    return t.sort_index()


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import average_precision_score
from matplotlib.ticker import PercentFormatter

INK = "#152f42"
GRAY = "#53697a"
N = "#0072B2"
P = "#B01878"
D = "#00816d"
RULE = "#d7e1e6"
HIT = "hit0.2"
COL = {"NIAPU": N, "PNA": P, "effect": D}
LABEL = {"NIAPU": "NIAPU", "PNA": "PNA", "effect": "Discovery |Δβ|"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.edgecolor": RULE,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def ranked(t, m):
    return t.sort_values(m, ascending=False, kind="stable")


def ap(t, m, c=0.2):
    return average_precision_score(t[f"hit{c}"], t[m]) if t[f"hit{c}"].any() else np.nan


def metrics(t, data):
    bins = {
        "all": t,
        "shared": t[t.NIAPU_list & t.PNA_list],
        **{f"class{i}": t[t.label.eq(i)] for i in [2, 3, 4, 5]},
    }
    stats = []
    gains = []
    checks = []
    for group, z in bins.items():
        for m in [*COL, "median", "maximum", *RUNS]:
            r = ranked(z, m)
            for c in CUTS:
                y = r[f"hit{c}"]
                stats.append([group, m, c, len(z), y.sum(), ap(z, m, c)])
                if m in COL:
                    for k, n in enumerate(y.cumsum(), 1):
                        gains.append([group, m, c, k, n, n / k])
        for chrom in sorted(z.CHR.unique()):
            y = z[z.CHR.ne(chrom)]
            checks.append(
                [
                    group,
                    chrom,
                    len(y),
                    ap(y, "NIAPU"),
                    ap(y, "PNA"),
                    ap(y, "PNA") - ap(y, "NIAPU"),
                ]
            )
    pd.DataFrame(
        stats, columns=["pool", "method", "cutoff", "sites", "supported", "AP"]
    ).to_csv(data / "average_precision.tsv", sep="\t", index=False)
    pd.DataFrame(
        gains, columns=["pool", "method", "cutoff", "k", "supported", "precision"]
    ).to_csv(data / "matched_gain.tsv", sep="\t", index=False)
    pd.DataFrame(
        checks,
        columns=["pool", "omitted_chr", "n", "NIAPU_AP", "PNA_AP", "AP_difference"],
    ).to_csv(data / "chromosome_sensitivity.tsv", sep="\t", index=False)


def page(num, title, subtitle):
    fig = plt.figure(figsize=(14, 9.5))

    def txt(x, y, s, sz=11, color=INK, bold=False, **kw):
        fig.text(
            x, y, s, fontsize=sz, color=color, weight="bold" if bold else "normal", **kw
        )

    txt(
        0.055,
        0.949,
        "BREAST CANCER     /     CpG PRIORITISATION                                      GSE66695   →   TCGA-BRCA",
        10,
        D,
        True,
    )
    txt(0.955, 0.949, f"{num}   /   2", 10, GRAY, True, ha="right")
    txt(0.055, 0.887, title, 23, INK, True)
    txt(0.055, 0.848, subtitle, 11.5, GRAY)
    return fig, txt


def panel(ax, title):
    ax.set_title(title, loc="left", size=14, weight="bold", pad=14)
    ax.grid(axis="y", color=RULE, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def gain(ax, z, limit):
    ax.plot([0, limit], [0, limit * z[HIT].mean()], ls="--", color="#8c9ca5", lw=1.3)
    for m in ("effect", "NIAPU", "PNA"):
        y = ranked(z, m)[HIT].head(limit).cumsum().to_numpy()
        ax.step(np.arange(limit + 1), np.r_[0, y], where="post", color=COL[m], lw=2)
        ax.text(
            limit * 1.025,
            y[-1],
            str(y[-1]),
            ha="left",
            va="center",
            color=COL[m],
            weight="bold",
        )
    ax.set(
        xlim=(0, limit * 1.10),
        ylim=(0, limit * 1.055),
        xlabel="Number of CpGs reviewed",
        ylabel="Supported CpGs",
    )
    ax.set_xticks(
        [0, 20, 50, 100, 150, 200] if limit == 200 else [0, 10, 20, 30, 40, 50]
    )


def overview(t):
    fig, txt = page(
        1,
        "NIAPU retrieves more supported sites. PNA finds a different subset.",
        "Both methods rank the same 1,202 measurable non-seed test CpGs. TCGA-BRCA supports 418 of them (34.8%).",
    )
    ax = fig.add_axes([0.09, 0.515, 0.385, 0.24])
    panel(ax, "A    Yield at a fixed review budget")
    gain(ax, t, 200)
    for x, m in zip([0.091, 0.215, 0.305], ["effect", "NIAPU", "PNA"]):
        txt(x, 0.724, LABEL[m], 10, COL[m], True)
    txt(0.366, 0.724, "– –  Random", 9, GRAY)
    ax = fig.add_axes([0.57, 0.515, 0.365, 0.24])
    panel(ax, "B    Average precision across all ranks")
    for i, c in enumerate(CUTS):
        for j, m in enumerate(["effect", "NIAPU", "PNA"]):
            val = ap(t, m, c)
            ax.barh(2 - i + 0.23 * (1 - j), val, height=0.17, color=COL[m])
            ax.text(
                val + 0.014,
                2 - i + 0.23 * (1 - j),
                f"{val:.3f}",
                va="center",
                color=COL[m],
                fontsize=9,
                weight="bold",
            )
    ax.set(
        xlim=(0, 1.10),
        yticks=[2, 1, 0],
        yticklabels=["0.10", "0.20", "0.30"],
        ylabel="Minimum external |Δβ|",
        xlabel="Average precision",
    )
    ax.grid(False)
    ax.grid(axis="x", color=RULE)
    txt(
        0.06,
        0.388,
        "C    Which supported CpGs does each shortlist contribute?",
        14,
        INK,
        True,
    )
    txt(
        0.06,
        0.35,
        "Original shortlist rules   •   NIAPU class 2 versus PNA class 2 in all five runs",
        10,
        GRAY,
    )
    ax = fig.add_axes([0.185, 0.14, 0.322, 0.18])
    groups = [
        ("NIAPU only", t.NIAPU_list & ~t.PNA_list, N),
        ("Both lists", t.NIAPU_list & t.PNA_list, INK),
        ("PNA only", ~t.NIAPU_list & t.PNA_list, P),
    ]
    for i, (name, mask, color) in enumerate(groups):
        total = mask.sum()
        n = t.loc[mask, HIT].sum()
        ax.barh(2 - i, total, color="#e5ebef", height=0.54)
        ax.barh(2 - i, n, color=color, height=0.54)
        ax.text(-7, 2 - i, name, ha="right", va="center", weight="bold", color=color)
        ax.text(
            total + 6,
            2 - i,
            f"{n} / {total}  ({n/total:.0%})",
            va="center",
            weight="bold",
            color=color,
        )
    ax.set_xlim(0, 350)
    ax.axis("off")
    txt(
        0.06,
        0.111,
        "Coloured portion = supported sites      Grey = remaining measured sites",
        9,
        GRAY,
    )
    txt(0.57, 0.388, "D    What changes at the top 50?", 14, INK, True)
    txt(0.57, 0.32, "40", 26, N, True)
    txt(0.64, 0.322, "NIAPU hits", 11, N, True)
    txt(0.765, 0.32, "25", 26, P, True)
    txt(0.832, 0.322, "PNA hits", 11, P, True)
    txt(0.57, 0.258, "Only four sites appear in both top 50 lists. Two pass.", 11)
    txt(0.57, 0.211, "PNA adds 23 supported sites outside NIAPU’s top 50,", 11)
    txt(0.57, 0.175, "while NIAPU adds 38 outside PNA’s top 50.", 11)
    txt(0.57, 0.116, "Discovery |Δβ| alone retrieves 50 of 50.", 11, D, True)
    txt(
        0.055,
        0.046,
        "Support requires external |Δβ| ≥ 0.20 unless varied in B, P < 0.01, BH FDR < 0.01 and concordant nonzero direction. The dashed line shows expected random yield.",
        9,
        GRAY,
    )
    return fig


def detail(t):
    fig, txt = page(
        2,
        "PNA brings eight low-ranked sites into its top 50",
        "These eight sites pass the 0.20 rule and belong to NIAPU class 5. This subgroup was identified after looking at the results.",
    )
    ax = fig.add_axes([0.095, 0.148, 0.422, 0.601])
    panel(ax, "A    Rank shifts across the shared test pool")
    ax.plot([1, len(t)], [1, len(t)], ls="--", color=GRAY, lw=1)
    promoted = t.PNA_list & ~t.NIAPU_list & t[HIT]
    for mask, color, size, alpha, label in [
        (~t[HIT], "#becbd3", 10, 0.48, "Outside criterion"),
        (t[HIT] & ~promoted, N, 13, 0.75, "Other supported sites"),
        (promoted, P, 40, 1, "Supported in PNA shortlist only"),
    ]:
        ax.scatter(
            t.loc[mask, "rank_NIAPU"],
            t.loc[mask, "rank_PNA"],
            s=size,
            c=color,
            alpha=alpha,
            lw=0,
            label=label,
        )
    ticks = [1, 300, 600, 900, 1200]
    ax.set(
        xlim=(-30, 1230),
        ylim=(1230, -30),
        xticks=ticks,
        yticks=ticks,
        xlabel="NIAPU rank   •   best at left",
        ylabel="PNA rank   •   best at top",
    )
    ax.annotate(
        "8 sites in PNA’s top 50",
        xy=(957, 43),
        xytext=(620, 225),
        arrowprops=dict(arrowstyle="->", color=P),
        color=P,
        fontsize=10,
        weight="bold",
    )
    ax.legend(loc="lower left", framealpha=0.95, edgecolor="none", fontsize=9)
    txt(0.57, 0.773, "B    All 10 supported PNA-only sites", 14, INK, True)
    z = t[promoted].sort_values("rank_PNA")
    xs = [0.57, 0.666, 0.775, 0.834, 0.888, 0.956]
    for x, s in zip(xs, ["CpG", "Gene", "NIAPU", "|Δβ|", "PNA", "TCGA Δβ"]):
        txt(x, 0.722, s, 10, GRAY, True, ha="left" if x < 0.75 else "right")
    for j, (site, row) in enumerate(z.iterrows()):
        y = 0.68 - j * 0.043
        for i, (x, s) in enumerate(
            zip(
                xs,
                [
                    site,
                    row.Genes,
                    str(row.rank_NIAPU),
                    str(row.rank_effect),
                    str(row.rank_PNA),
                    f"{row[EXTERNAL]:+.3f}",
                ],
            )
        ):
            txt(
                x,
                y,
                s,
                10,
                P if i == 4 else INK,
                i == 4,
                ha="left" if x < 0.75 else "right",
            )
    txt(
        0.57,
        0.235,
        "NIAPU, discovery |Δβ| and PNA are ranks. TCGA Δβ is a signed effect.",
        9,
        GRAY,
    )
    txt(0.57, 0.175, "The subgroup result needs replication", 12, INK, True)
    txt(
        0.57,
        0.129,
        "Within class 5, PNA finds 11 of 11 supported sites in its first 50.",
        10,
    )
    txt(0.57, 0.095, "NIAPU finds 8. Discovery |Δβ| also finds all 11.", 10)
    txt(
        0.055,
        0.039,
        "PNA-only means absent from NIAPU’s class-2 shortlist. Ties are ordered by CpG identifier. None of the 10 sites passes the stricter |Δβ| ≥ 0.30 criterion.",
        9,
        GRAY,
    )
    return fig


def export(raw, folder):
    base = folder / "generated/consensus_delta_beta"
    data = base / "data/ranking_evidence"
    data.mkdir(exist_ok=True, parents=True)
    t = raw[raw.measured].copy()
    t["effect"] = t[INTERNAL].abs()
    for m in COL:
        t["rank_" + m] = t[m].rank(method="first", ascending=False).astype(int)
    metrics(t, data)
    budget = []
    for initial in (20, 50, 100, 200, 342):
        remaining = t[t.rank_NIAPU > initial]
        for method in COL:
            for k in (20, 50):
                chosen = ranked(remaining, method).head(k)
                budget.append([initial, method, k, chosen[HIT].sum()])
    pd.DataFrame(
        budget,
        columns=[
            "initial_NIAPU",
            "next_method",
            "additional_sites",
            "additional_supported",
        ],
    ).to_csv(data / "incremental_yield.tsv", sep="\t", index=False)
    t.to_csv(data / "ranked_sites.tsv", sep="\t")
    promoted = t.PNA_list & ~t.NIAPU_list & t[HIT]
    t[promoted].sort_values("rank_PNA").to_csv(
        data / "PNA_only_supported.tsv", sep="\t"
    )
    t[t.NIAPU_list & ~t.PNA_list & t[HIT]].sort_values("rank_NIAPU").to_csv(
        data / "NIAPU_only_supported.tsv", sep="\t"
    )
    # The figure annotations describe this specific archived experiment.
    assert (len(t), t[HIT].sum(), promoted.sum(), t.loc[promoted, "hit0.3"].sum()) == (
        1202,
        418,
        10,
        0,
    )
    assert (
        t.loc[promoted, "rank_PNA"].le(50) & t.loc[promoted, "label"].eq(5)
    ).sum() == 8
    a, b = t.rank_NIAPU.le(50), t.rank_PNA.le(50)
    assert [(mask.sum(), t.loc[mask, HIT].sum()) for mask in [a, b, a & b]] == [
        (50, 40),
        (50, 25),
        (4, 2),
    ]
    for pool, counts in [(t, [40, 25, 50]), (t[t.label.eq(5)], [8, 11, 11])]:
        assert [ranked(pool, m)[HIT].head(50).sum() for m in COL] == counts
    assert t.loc[t.label.eq(5), HIT].sum() == 11
    plots = base / "plots"
    stem = "PNA_vs_NIAPU_ranking_evidence_TCGA-BRCA"
    with PdfPages(plots / (stem + ".pdf")) as pdf:
        for i, func in enumerate([overview, detail], 1):
            fig = func(t)
            pdf.savefig(fig)
            for ext in ["png", "svg"]:
                fig.savefig(plots / f"{stem}_{i}.{ext}", dpi=220)
            plt.close(fig)


if __name__ == "__main__":
    folder = ROOT / "data_corr_0.33_knn_n_3000_n_neg_10000"
    export(build(folder), folder)
