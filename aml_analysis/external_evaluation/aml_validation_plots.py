"""Rank test CpGs by discovery evidence and assess external support in AML cohorts."""

import argparse
import json
from scipy.stats import t
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


from collections import Counter
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

from replication_metrics import EXTERNAL, INTERNAL, annotate_candidates, external_inference

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
from post_evaluation_support import panel_threshold, classifiers, publication, candidate_comparison
from post_evaluation_support.publication import STYLE, save_ranked_distributions

from gse124413 import SERIES as ACCESSION, RESULTS

from aml_figure_style import SEED, NIAPU, PNA, MARKERS, INK, MUTED

GROUPS = ("Seeds", "NIAPU alone", "PNA prioritised")
COLORS = ("#D55E00", "#0072B2", "#B01878")


def pna_rankings(config):
    dataset = Path(config.p_base)
    generated = dataset / "generated"
    group = generated / "data"
    suffix = "PNA_" + dataset.name.removeprefix("data_")
    runs = []
    for i in range(1, 6):
        calls = pd.read_table(
            generated / "evaluation" / f"run{i}" / f"likely_positive_all_predictions_{suffix}.tsv",
            usecols=["CpG_ID", "prediction_group", "pred_labels", "pred_probs", INTERNAL],
        )
        calls = calls.loc[calls.prediction_group.eq("likely_positive") & calls.pred_labels.eq(2)]
        if calls.groupby("CpG_ID")[INTERNAL].nunique().gt(1).any():
            raise ValueError(f"Original effects differ within run {i}")
        runs.append(
            calls.groupby("CpG_ID")
            .agg(ranking_score=("pred_probs", "max"), **{INTERNAL: (INTERNAL, "first")})
            .assign(run=i)
        )
    calls = pd.concat(runs)
    effects = calls.groupby(level=0)[INTERNAL]
    if (effects.max() - effects.min()).abs().gt(1e-8).any():
        raise ValueError("Original effects differ across runs")
    pna = (
        calls.groupby(level=0)
        .agg(
            ranking_score=("ranking_score", "mean"),
            n_runs=("run", "nunique"),
            **{INTERNAL: (INTERNAL, "mean")},
        )
        .reset_index()
    )
    membership = pd.read_csv(group / "PNA_likely_positive_cpg_membership.csv").set_index("cpg")
    if not pna.set_index("CpG_ID").n_runs.eq(membership.n_runs).all() or len(pna) != len(membership):
        raise ValueError("PNA prediction union fails the membership audit")
    pna["group"] = "PNA prioritised"
    pna["ranking_method"] = "Mean maximum class-2 probability in runs calling the CpG likely positive"
    return pna


def rankings(config):
    dataset = Path(config.p_base)
    from compare_predictions import internal_statistics

    manifest = pd.read_csv(config.p_split_manifest)
    test = manifest.loc[manifest.split.eq("test")]
    seed_ids = test.loc[test.source.eq("seed"), "feature_name"].str.split("_").str[0].unique()
    seed = (
        pd.read_table(ROOT / "train_gnn" / config.p_seeds)
        .set_index("CpG_ID")
        .loc[seed_ids, ["deltaBeta_AML_minus_Normal"]]
    )
    seed = (
        seed.rename_axis("CpG_ID").reset_index().rename(columns={"deltaBeta_AML_minus_Normal": INTERNAL})
    )
    seed["group"] = "Seeds"
    niapu = pd.read_csv(
        dataset / "preprocessed/out_gene_rankings_aml_test.csv",
        sep=r"\s+",
        header=None,
        names=["node", "score", "label"],
    )
    niapu["CpG_ID"] = niapu.node.str.split("_", n=1).str[0]
    niapu_score = niapu.loc[niapu.label.eq(2)].groupby("CpG_ID").score.max()
    if not set(niapu.node) <= set(test.feature_name) or not niapu.node.is_unique:
        raise ValueError("NIAPU rankings do not match test nodes")
    positive = niapu.loc[niapu.label.eq(2), ["node"]].rename(columns={"node": "test_gene_names"})
    effects_niapu = internal_statistics(
        [positive], config.p_combined_pos_neg_signals, config.p_sample_metadata, config.p_arrays
    )
    pna = pna_rankings(config)
    seed["ranking_score"] = seed[INTERNAL].abs()
    seed["ranking_method"] = "Absolute GSE58477 delta beta"
    niapu = effects_niapu[["CpG_ID", INTERNAL]].copy()
    niapu["group"] = "NIAPU alone"
    niapu["ranking_score"] = niapu.CpG_ID.map(niapu_score)
    niapu["ranking_method"] = "Maximum NIAPU class-2 node score"
    combined = pd.concat([seed, niapu, pna], ignore_index=True)
    if (
        combined[[INTERNAL, "ranking_score"]].isna().any().any()
        or combined.duplicated(["group", "CpG_ID"]).any()
    ):
        raise ValueError("Missing or duplicated discovery effects or ranking scores")
    return combined


def save(fig, folder, name, accession=ACCESSION):
    for extension in ("pdf", "png", "svg"):
        fig.savefig(
            folder / f"{name}_{accession}.{extension}",
            dpi=450 if accession.startswith("GSE124413") and "composite" in name else 220,
            facecolor="white",
        )
    plt.close(fig)


def draw_venn(ax, sets, colors=COLORS):
    counts = Counter(tuple(probe in sites for sites in sets) for probe in set.union(*sets))
    for center, color in zip([(-0.67, 0.35), (0.67, 0.35), (0, -0.64)], colors):
        ax.add_patch(Circle(center, 1.1, fc=to_rgba(color, 0.15), ec=color, lw=1.6))
    positions = {
        (1, 0, 0): (-1.18, 0.53),
        (0, 1, 0): (1.18, 0.53),
        (0, 0, 1): (0, -1.25),
        (1, 1, 0): (0, 0.82),
        (1, 0, 1): (-0.65, -0.50),
        (0, 1, 1): (0.65, -0.50),
        (1, 1, 1): (0, -0.10),
    }
    for region, position in positions.items():
        ax.text(*position, str(counts[region]), ha="center", va="center")
    for name, sites, color, position in zip(
        GROUPS, sets, colors, [(-1.05, 1.54), (1.05, 1.54), (0, -1.92)]
    ):
        ax.text(*position, f"{name} ({len(sites)})", color=color, ha="center")
    ax.set(xlim=(-2.2, 2.2), ylim=(-2.06, 1.74), aspect="equal")
    ax.axis("off")


def plot_ranked(groups, output, flag, label, name, accession):
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for rows, group, color in zip(groups, GROUPS, COLORS):
        k = [0, *rows.k]
        all_count = [0, *rows[flag].cumsum()]
        new_count = [0, *rows[f"new_{flag}"].cumsum()]
        ax.step(k, all_count, where="post", ls="--", alpha=0.5, color=color)
        ax.step(
            k,
            new_count,
            where="post",
            color=color,
            label=f"{group}: {all_count[-1]} total, +{new_count[-1]} new",
        )
        added = rows[rows[f"new_{flag}"]]
        ax.scatter(added.k, added[f"cumulative_new_{flag}"], color=color, s=9)
    ax.set(
        xlabel="Top k unique CpGs within each group",
        ylabel=f"Cumulative CpGs {label}",
        title=f"{accession}: {label.capitalize()}",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.text(
        0.5,
        -0.20,
        "Solid: new to earlier groups in seed → NIAPU → PNA order. Dashed: all matches.",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
    )
    save(fig, output, name, accession)


EPIC_THRESHOLD = 0.20


def support_threshold(accession):
    return EPIC_THRESHOLD if accession == "GSE124413" else panel_threshold("AML")


def plot_composite(table, groups, summary, sets, output, accession=ACCESSION, effect_threshold=None):
    cohort = accession.split("_intersection_ge_")[0]
    if effect_threshold is None:
        effect_threshold = support_threshold(cohort)
    ink, muted = INK, MUTED
    colors = (SEED, NIAPU, PNA) if cohort == "GSE124413" else COLORS
    style = {**STYLE, "text.color": ink, "axes.labelcolor": ink}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(13, 9))
        fig.text(
            0.5,
            0.96,
            f"AML external methylation support · {cohort}",
            ha="center",
            va="center",
            fontsize=18,
            fontweight="normal",
        )
        fig.text(
            0.5,
            0.91,
            f"External |Δβ| ≥ {effect_threshold:.2f}   ·   P < 0.01   ·   FDR < 0.01   ·   Concordant nonzero effects",
            ha="center",
            color=muted,
            fontsize=13,
        )
        fig.add_artist(
            Line2D([0.04, 0.96], [0.88, 0.88], transform=fig.transFigure, color="#CBD6DE", lw=0.8)
        )
        a = fig.add_axes([0.085, 0.205, 0.425, 0.615])
        b = fig.add_axes([0.565, 0.585, 0.395, 0.215])
        c = fig.add_axes([0.56, 0.055, 0.405, 0.42])
        for x, y, title in [
            (0.297, 0.835, "A   Methylation effects by cohort"),
            (0.762, 0.835, "B   External support by group"),
            (0.762, 0.497, "C   Overlap of supported CpGs"),
        ]:
            fig.text(x, y, title, ha="center", fontsize=15, fontweight="normal")
        limit = max(0.60, table[[INTERNAL, EXTERNAL]].abs().max().max() + 0.04)
        a.axhline(0, color="#cdd7de", lw=0.75)
        a.axvline(0, color="#cdd7de", lw=0.75)
        a.axline((0, 0), slope=1, color="#8195a5", lw=0.9, ls=":")
        a.axhspan(-effect_threshold, effect_threshold, color="#f2f5f8", zorder=-1)
        for threshold in (-effect_threshold, effect_threshold):
            a.axhline(threshold, color="#627689", ls="--", lw=1.05)
        markers = [MARKERS[k] for k in ("Seeds", "NIAPU", "PNA")]
        measured = table.loc[table.measured]
        expected = (
            measured[EXTERNAL].abs().ge(effect_threshold)
            & measured.External_p_value.lt(0.01)
            & measured.External_FDR.lt(0.01)
            & measured.External_testable.eq(True)
            & (measured[INTERNAL] * measured[EXTERNAL]).gt(0)
        )
        if not measured.within_criterion.eq(expected).all():
            raise ValueError("Panel A flags disagree with the displayed support criteria")
        failed = measured.loc[~expected].drop_duplicates("CpG_ID")
        a.scatter(
            failed[INTERNAL],
            failed[EXTERNAL],
            marker="x",
            s=13,
            color="#85919e",
            lw=0.7,
            alpha=0.62,
            zorder=2,
        )
        for i, (rows, name, color) in enumerate(zip(groups, GROUPS, colors)):
            subset = rows.loc[rows.measured & rows.within_criterion]
            points = a.scatter(
                subset[INTERNAL],
                subset[EXTERNAL],
                marker=markers[i],
                s=[52, 78, 19][i],
                zorder=[5, 3, 4][i],
                facecolor=color,
                edgecolor="white",
                lw=0.55,
            )
            # Keep glyph edges out of the excluded band without moving point centers.
            from matplotlib.path import Path as PlotPath

            outside = PlotPath.make_compound_path_from_polys(
                np.array(
                    [
                        [[-limit, y0], [limit, y0], [limit, y1], [-limit, y1]]
                        for y0, y1 in [(-limit, -effect_threshold), (effect_threshold, limit)]
                    ]
                )
            )
            points.set_clip_path(outside, a.transData)
            total = int(summary.loc[name, "measured"])
            passed = int(summary.loc[name, "within_criterion"])
            fraction = passed / total if total else 0
            y = 2 - i
            b.barh(y, 1, height=0.29, color=to_rgba(color, 0.12), edgecolor="none")
            b.barh(y, fraction, height=0.29, color=color)
            b.text(0, y + 0.24, name, color=color, va="bottom")
            value = f"{passed} / {total}  ({fraction:.1%})" if total else "No measurements"
            b.text(1, y + 0.24, value, ha="right", va="bottom")
        b.set(xlim=(0, 1), ylim=(-0.25, 2.85))
        b.axis("off")
        a.set(
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            aspect="equal",
            xlabel="GSE58477 Δβ",
            ylabel=f"{cohort} Δβ",
        )
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["bottom", "left"]].set_color("#99aab6")
        a.legend(
            handles=[
                Line2D([], [], marker=m, ms=6, color=color, ls="none", label=name)
                for m, name, color in zip(markers, GROUPS, colors)
            ]
            + [Line2D([], [], marker="x", color="#788794", ls="none", label="Does not pass")],
            loc="upper left",
            frameon=False,
            fontsize=12,
            handletextpad=0.3,
        )
        fig.text(
            0.297,
            0.112,
            "Shaded band: |external Δβ| below cutoff",
            ha="center",
            fontsize=11,
        )
        draw_venn(c, sets, colors)
        if "_intersection_ge_" in accession:
            fig.text(
                0.5, 0.015, "PNA CpGs common to all five runs", ha="center", fontsize=12, color=muted
            )
        save(fig, output, "test_seeds_pna_external_support_composite", accession)


def export_comparison(output, ranked, stats, effect_threshold, accession=ACCESSION):
    data, plots = output / "data", output / "plots"
    for folder in (data, plots):
        folder.mkdir(parents=True, exist_ok=True)
    table = ranked.merge(stats, on="CpG_ID", how="left", validate="many_to_one")
    table["measured"] = table[f"Healthy_{accession}_n"].gt(0) & table[f"AML_{accession}_n"].gt(0)
    table = annotate_candidates(
        table, effect_threshold=effect_threshold, p_value_threshold=0.01, fdr_threshold=0.01
    )
    table["within_criterion"] = table.Meets_exploratory_criterion & table.External_testable.eq(True)
    groups = [table.loc[table.group.eq(name)].sort_values("k").copy() for name in GROUPS]
    summary = counts(table)
    for flag, label, name in [
        ("measured", "measured in both groups", "aml_seeds_niapu_pna_external"),
        ("within_criterion", "within external criterion", "aml_seeds_niapu_pna_within_criterion"),
    ]:
        seen = set()
        sets = []
        for rows, group in zip(groups, GROUPS):
            sites = set(rows.loc[rows[flag], "CpG_ID"])
            rows[f"new_{flag}"] = rows[flag] & ~rows.CpG_ID.isin(seen)
            rows[f"cumulative_new_{flag}"] = rows[f"new_{flag}"].cumsum()
            rows[f"cumulative_{flag}"] = rows[flag].cumsum()
            summary.loc[group, f"new_{flag}"] = len(sites - seen)
            seen.update(sites)
            sets.append(sites)
        member = pd.DataFrame({"CpG_ID": sorted(seen)})
        for group, sites in zip(GROUPS, sets):
            member[group] = member.CpG_ID.isin(sites)
        member.to_csv(data / f"{name}_venn_cpgs_{accession}.tsv", sep="\t", index=False)
        fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
        ax.set_title(f"{accession}: CpGs {label}")
        draw_venn(ax, sets)
        save(fig, plots, f"{name}_venn", accession)
        plot_ranked(groups, plots, flag, label, f"{name}_top_k", accession)
    pd.concat(groups).to_csv(data / f"aml_seeds_niapu_pna_top_k_{accession}.tsv", sep="\t", index=False)
    summary.to_csv(data / f"aml_seeds_niapu_pna_external_summary_{accession}.tsv", sep="\t")
    print(summary.to_string(), flush=True)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, (group, color) in enumerate(zip(GROUPS, COLORS)):
        row = summary.loc[group]
        ax.barh(i, row.measured, color=color, height=0.57)
        ax.barh(i, row.total - row.measured, left=row.measured, color=to_rgba(color, 0.17), height=0.57)
        ax.text(row.total + 8, i, f"{int(row.measured)}/{int(row.total)}", va="center")
    ax.set(
        yticks=range(3),
        yticklabels=GROUPS,
        xlabel="Unique CpGs",
        xlim=(0, summary.total.max() * 1.19),
        title=f"{accession}: CpGs measured in controls and AML",
    )
    ax.invert_yaxis()
    save(fig, plots, "aml_seeds_niapu_pna_external_overlap", accession)
    plot_composite(
        table,
        groups,
        summary,
        [set(rows.loc[rows.within_criterion, "CpG_ID"]) for rows in groups],
        plots,
        accession,
        effect_threshold,
    )
    return table


def counts(table):
    return (
        table.groupby("group")
        .agg(
            total=("CpG_ID", "size"),
            measured=("measured", "sum"),
            within_criterion=("within_criterion", "sum"),
        )
        .reindex(GROUPS, fill_value=0)
    )


def render_validation(
    config, selected, beta, meta, *, generated=None, reference=None, accession=ACCESSION
):
    """Match the BC ranking design, using only AML discovery scores for ordering."""
    generated = generated or Path(config.p_base) / "generated"
    group = generated / "consensus_delta_beta"
    dist = generated / "external_delta_beta"
    threshold = support_threshold(accession)
    if (
        set(meta.series) != {accession}
        or meta.label.value_counts().to_dict()
        != {



            "GSE124413": {1: 459, 0: 41},
        }[accession]
    ):
        raise ValueError("Unexpected external cohort counts")
    ranked = rankings(config)
    ranked = ranked.loc[ranked.group.ne(GROUPS[-1]) | ranked.n_runs.eq(5)].copy()
    ranked = ranked.sort_values(["group", "ranking_score", "CpG_ID"], ascending=[True, False, True])
    ranked["k"] = ranked.groupby("group").cumcount() + 1
    # Compute BH on the complete array before restricting to ranked sites.
    if reference is None:
        reference = external_inference(pd.read_table(RESULTS / "shared_cpg_statistics.tsv"))
    stats = reference.loc[reference.CpG_ID.isin(ranked.CpG_ID)]
    table = export_comparison(group, ranked, stats, threshold, accession)
    passed = table.loc[table.group.eq(GROUPS[-1]) & table.within_criterion]
    if set(passed.CpG_ID) != set(selected.CpG_ID):
        raise ValueError("External ranking and five-run AML candidate panel disagree")
    baseline = set(table.loc[table.group.ne(GROUPS[-1]), "CpG_ID"])
    table["PNA_only"] = table.group.eq(GROUPS[-1]) & ~table.CpG_ID.isin(baseline)
    for cutoff in (0.10, 0.20, 0.30):
        result = annotate_candidates(
            table, effect_threshold=cutoff, p_value_threshold=0.01, fdr_threshold=0.01
        )
        result["within_criterion"] = result.Meets_exploratory_criterion & result.External_testable.eq(
            True
        )
        frames = [result.loc[result.group.eq(name)] for name in GROUPS]
        sets = [set(frame.loc[frame.within_criterion, "CpG_ID"]) for frame in frames]
        tag = f"{accession}_intersection_ge_{cutoff:.2f}"
        stem = f"test_seeds_pna_external_support_composite_{tag}"
        summary = counts(result)
        result.to_csv(group / "data" / f"{stem}_cpgs.tsv", sep="\t", index=False)
        summary.to_csv(group / "data" / f"{stem}_counts.tsv", sep="\t")
        plot_composite(result, frames, summary, sets, group / "plots", tag, cutoff)
    panel = selected.sort_values("External_delta_beta", key=lambda v: v.abs(), ascending=False)
    beta = beta.loc[meta.index, panel.CpG_ID]
    delta = beta[meta.label.eq(1)].mean() - beta[meta.label.eq(0)].mean()
    np.testing.assert_allclose(delta, panel.External_delta_beta, atol=1e-10, rtol=0)
    for part in ("data", "plots"):
        (dist / part).mkdir(exist_ok=True, parents=True)
    panel.to_csv(dist / "data" / f"selected_cpgs_{accession}.tsv", sep="\t", index=False)
    beta.to_csv(dist / "data" / f"external_beta_{accession}.tsv.gz", sep="\t")
    meta.to_csv(dist / "data" / f"external_samples_{accession}.tsv", sep="\t")
    save_ranked_distributions(
        dist, panel, beta, meta, "AML", accession, "Healthy"
    )


def discrimination(predictions, accession, count, limitation):
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained")
    for ax in (roc, pr):
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), aspect="equal")
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    roc.plot([0, 1], [0, 1], ":", color="#777777", label="Chance")
    pr.axhline(predictions.label.mean(), ls=":", color="#777777", label="AML prevalence")
    for name in classifiers.plotted_models(predictions):
        rows = predictions.loc[predictions.model.eq(name)]
        y, p = rows.label, rows.probability
        color = classifiers.COLORS[name]
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        roc.plot(fpr, tpr, color=color, lw=2, label=f"{name}  {roc_auc_score(y, p):.3f}")
        pr.step(
            recall,
            precision,
            where="post",
            color=color,
            lw=2,
            label=f"{name}  {average_precision_score(y, p):.3f}",
        )
    roc.set(xlabel="1 − specificity", ylabel="Sensitivity", title="A   ROC · AUROC")
    pr.set(xlabel="Recall", ylabel="Precision", title="B   Precision–recall · AP")
    roc.legend(loc="lower right", fontsize=9)
    pr.legend(loc="lower left", fontsize=9)
    fig.suptitle(
        f"{accession} external classification · {count} PNA-prioritised CpGs\n{limitation}", fontsize=13
    )
    return fig


def panel_plots(original, ometa, external, emeta, panel, group, accession):
    control = "Healthy marrow"
    case = {


        "GSE124413": "Childhood AML",

    }[accession]
    stem = f"candidate_methylation_effects_{accession}"
    for name, matrix, meta, effect in [
        ("Original", original, ometa, "Internal_delta_beta"),
        ("External", external, emeta, "External_delta_beta"),
    ]:
        tumor, normal = matrix.loc[meta.label.eq(1)], matrix.loc[meta.label.eq(0)]
        a, b = tumor.var() / tumor.count(), normal.var() / normal.count()
        df = (a + b) ** 2 / (a * a / (tumor.count() - 1) + b * b / (normal.count() - 1))
        delta = tumor.mean() - normal.mean()
        margin = t.ppf(0.975, df) * np.sqrt(a + b)
        panel[f"{name}_patient_delta"] = panel.CpG_ID.map(delta)
        panel[f"{name}_CI95_low"] = panel.CpG_ID.map(delta - margin)
        panel[f"{name}_CI95_high"] = panel.CpG_ID.map(delta + margin)
        np.testing.assert_allclose(panel[f"{name}_patient_delta"], panel[effect], atol=2e-9, rtol=0)
    panel.to_csv(group / "data" / f"{stem}.tsv", sep="\t", index=False)
    fig = publication.forest_figure(panel, "AML")
    fig.suptitle(f"{accession} · original and external methylation effects", fontsize=19, y=0.985)
    publication.save_publication(fig, group, stem)

    order = emeta.sort_values("label", kind="stable").index
    n_normal = int(emeta.label.eq(0).sum())
    fig, ax = plt.subplots(figsize=(10.5, 6.6), layout="constrained")
    image = ax.imshow(
        external.loc[order, panel.CpG_ID].T,
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        rasterized=True,
    )
    ax.axvline(n_normal - 0.5, color="white", lw=1.5)
    ax.set_xticks(
        [(n_normal - 1) / 2, (n_normal + len(order) - 1) / 2],
        [f"{control} (n={n_normal})", f"{case} (n={len(order) - n_normal})"],
    )
    ax.set_yticks(range(len(panel)), panel.CpG_ID, fontsize=8)
    ax.set_title(f"{accession} · {len(panel)} prioritised CpGs across patients")
    fig.colorbar(image, ax=ax, label="Methylation β")
    publication.save_publication(fig, group, f"external_patient_heatmap_{accession}")

    projection = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), PCA(n_components=2, svd_solver="full")
    )
    projection.fit(original)
    points = pd.DataFrame(
        projection.transform(external), index=external.index, columns=["PC1", "PC2"]
    ).join(emeta.label)
    points.to_csv(group / "data" / f"external_candidate_pca_{accession}.tsv", sep="\t")
    fig, ax = plt.subplots(figsize=(7, 5.6), layout="constrained")
    for label, name, color in [(0, control, "#0072B2"), (1, case, "#D55E00")]:
        rows = points.loc[points.label.eq(label)]
        ax.scatter(rows.PC1, rows.PC2, alpha=0.64, s=18, color=color, label=f"{name} (n={len(rows)})")
    pc1, pc2 = projection[-1].explained_variance_ratio_
    ax.set(
        title=f"{accession} · projection onto GSE58477 principal components",
        xlabel=f"PC1 ({pc1:.1%} of GSE58477 variance)",
        ylabel=f"PC2 ({pc2:.1%} of GSE58477 variance)",
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    publication.save_publication(fig, group, f"external_candidate_pca_{accession}")


def render_patient_plots(group, features, emeta, accession):
    """Reuse the fitted classifiers only if the feature and patient IDs agree."""
    data = group / "data"
    methods = json.loads((data / "methods.json").read_text())
    if methods["features"] != features or methods["external_cohorts"] != [accession]:
        raise ValueError("Saved classification panel differs. Rerun --stage accumulate")
    original = pd.read_table(data / "original_candidate_beta.tsv.gz", index_col=0)
    ometa = pd.read_table(data / "original_patient_annotations.tsv", index_col=0)
    if set(ometa.series) != {"GSE58477"} or ometa.label.value_counts().to_dict() != {1: 62, 0: 10}:
        raise ValueError("Expected 72 GSE58477 discovery samples")
    predictions = pd.read_table(data / "candidate_cohort_predictions.tsv")
    metrics = pd.read_table(data / "candidate_cohort_performance.tsv")
    transfer = "external_transfer_selected_cohort"
    observed = predictions.loc[predictions.cohort.eq(transfer)]
    if observed.model.nunique() != 4:
        raise ValueError("Expected all four patient classifiers")
    aucs = []
    for (model, cohort), rows in predictions.groupby(["model", "cohort"]):
        meta = emeta if cohort == transfer else ometa
        ordered = rows.set_index("sample_id", verify_integrity=True).sort_index()
        if not ordered.label.equals(meta.label.sort_index()) or set(rows.series) != set(meta.series):
            raise ValueError(f"{model}: incorrect sample IDs or cohort labels")
        aucs.append(
            dict(
                model=model,
                cohort=cohort,
                AUROC=roc_auc_score(rows.label, rows.probability),
                average_precision=average_precision_score(rows.label, rows.probability),
            )
        )
    metrics.merge(pd.DataFrame(aucs), on=["model", "cohort"], validate="one_to_one").to_csv(
        data / f"candidate_cohort_performance_{accession}.tsv", sep="\t", index=False
    )
    with plt.rc_context(STYLE):
        limitation = "Trained on GSE58477 · independent 450K cohort"
        fig = discrimination(observed, accession, len(features), limitation)
        publication.save_publication(fig, group, f"external_ROC_PR_{accession}")
        fig = candidate_comparison.cohort_confusion_figure(
            predictions,
            "AML",
            f"GSE58477 and {accession} · {len(features)} prioritised CpGs · independent transfer",
            external_control_label="Healthy",
        )
        publication.save_publication(fig, group, f"candidate_cohort_confusion_matrices_{accession}")
if __name__ == "__main__":
    from validate_gse124413 import main
    main()
