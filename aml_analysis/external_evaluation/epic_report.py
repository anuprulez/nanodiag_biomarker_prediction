"""Extend GSE124413 validation using the saved five-run AML predictions."""

from pathlib import Path
import argparse, json, gc
import numpy as np
import pandas as pd
import aml_validation_plots as plots
from post_evaluation_support import classifiers, foundations
from post_evaluation_support.publication import save_publication as save
from sklearn.model_selection import StratifiedKFold
import torch


def folder():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    return parser.parse_args().folder.resolve() / "generated"


import matplotlib.pyplot as plt
import pymupdf
from sklearn.metrics import roc_auc_score, average_precision_score
from replication_metrics import INTERNAL, EXTERNAL
from epic_comparisons import compare

blue, red = "#086996", "#bc481e"


def extra(base):
    accession = "GSE124413" if base.name == "generated" else base.name
    out = base / "model_comparisons"
    data = out / "data"
    summary = pd.read_table(data / "model_summary.tsv")
    groups = ["likely_positive", "negative"]
    titles = ["Predicted likely positive", "Predicted negative"]
    for mode in ["criterion", "sensitivity", "shift"]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
        for ax, group, title in zip(axes, groups, titles):
            a = summary[summary.group.eq(group)]
            if mode == "criterion":
                z = (
                    a[a.run.ne("intersection") & a.threshold.eq(plots.EPIC_THRESHOLD)]
                    .groupby("model")
                    .percent.agg(["mean", "std"])
                )
                ax.barh(z.index, z["mean"], xerr=z["std"], color=blue, capsize=3)
                if z["mean"].max() == 0:
                    ax.set_xlim(0, 1)
                    ax.text(0.5, 0.5, "No sites passed in any run", ha="center", transform=ax.transAxes)
                ax.set_xlabel("Passing sites among measured predictions (%)")
            elif mode == "sensitivity":
                z = a[a.run.eq("intersection")].pivot(
                    index="model", columns="threshold", values="percent"
                )
                z.plot.barh(ax=ax, color=[blue, "#399f8b", red], width=0.76)
                ax.set_xlabel("Passing sites among measured five-run sites (%)")
                ax.legend(title="Minimum |Δβ|")
            else:
                z = {}
                for model in sorted(a.model.unique()):
                    frame = pd.read_table(data / f"{model}_{group}.tsv")
                    frame = frame[frame.measured & frame.n_runs.eq(5)]
                    z[model] = frame[EXTERNAL] - frame[INTERNAL]
                ax.boxplot(list(z.values()), vert=False, showfliers=False)
                ax.set_yticks(range(1, len(z) + 1), list(z))
                ax.axvline(0, color=red, ls=":")
                ax.set_xlabel(f"{accession} Δβ − GSE58477 Δβ")
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.2)
            ax.set_ylabel("")
        fig.suptitle(
            f"{accession}   •   "
            + {
                "criterion": f"Mean support over five runs at |Δβ| ≥ {plots.EPIC_THRESHOLD:.2f} (± SD)",
                "sensitivity": "Sensitivity to the external effect threshold",
                "shift": "Effect shifts for five-run predictions",
            }[mode],
            fontsize=17,
        )
        save(fig, out, mode)
    a = pd.read_table(data / "PNA_likely_positive.tsv")
    t = a[a.Meets_exploratory_criterion].sort_values(EXTERNAL)
    fig, (ax, grid) = plt.subplots(
        1, 2, figsize=(12, max(7, 2 + 0.32 * len(t))), width_ratios=[2, 1], layout="constrained"
    )
    y = np.arange(len(t))
    ax.hlines(y, t[INTERNAL], t[EXTERNAL], color="#aab4bd")
    for col, name, color in [(INTERNAL, "GSE58477", blue), (EXTERNAL, accession, red)]:
        ax.scatter(t[col], y, c=color, label=name)
    ax.axvline(plots.EPIC_THRESHOLD, ls=":", color="gray")
    ax.set_yticks(y, t.CpG_ID)
    ax.set_xlabel("AML − control Δβ")
    ax.legend()
    grid.imshow(
        t[[f"run{i}" for i in range(1, 6)]].notna(),
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1.3,
        origin="lower",
    )
    grid.set_xticks(range(5), range(1, 6))
    grid.set_yticks([])
    grid.set_xticks(np.arange(4) + 0.5, minor=True)
    grid.set_yticks(np.arange(len(t) - 1) + 0.5, minor=True)
    grid.grid(which="minor", color="white", lw=1)
    for i, (_, row) in enumerate(t.iterrows()):
        for j in range(5):
            if pd.notna(row[f"run{j + 1}"]):
                grid.text(j, i, "✓", color="white", ha="center", va="center")
    grid.set_xlabel("PNA run predicting likely positive")
    ax.set_ylim(-0.5, len(t) - 0.5)
    fig.suptitle(
        f"{accession}   •   {len(t)} of {a.measured.sum()} measured sites in the PNA union passed at {plots.EPIC_THRESHOLD:.2f}",
        fontsize=16,
    )
    save(fig, out, "union_effects")
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    z = a[a.measured]
    for i in range(1, 6):
        part = z[z.n_runs.eq(i)]
        ax.scatter(part[INTERNAL], part[EXTERNAL], label=f"{i} runs (n={len(part)})", alpha=0.75, s=24)
    ax.axhline(plots.EPIC_THRESHOLD, ls=":", color="grey")
    ax.axhline(-plots.EPIC_THRESHOLD, ls=":", color="grey")
    ax.legend()
    ax.set(
        title=f"{accession}   •   PNA predictions by run frequency",
        xlabel="GSE58477 Δβ",
        ylabel=f"{accession} Δβ",
    )
    save(fig, out, "union_frequency")
    calls = pd.read_table(base / f"consensus_delta_beta/data/aml_seeds_niapu_pna_top_k_{accession}.tsv")
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(13, 6), width_ratios=[1.4, 1], layout="constrained")
    for j, (label, c) in enumerate([("Seeds", red), ("PNA prioritised", blue)]):
        group = calls[calls.group.eq(label) & calls.measured]
        passed = group.within_criterion
        ax.scatter(group[INTERNAL], group[EXTERNAL], facecolors="none", edgecolors=c, label=label)
        ax.scatter(group.loc[passed, INTERNAL], group.loc[passed, EXTERNAL], color=c)
        bars.bar(j, 100, color="#e1e9ee")
        rate = 100 * passed.mean()
        bars.bar(j, rate, color=c)
        bars.text(j, rate + 2, f"{passed.sum()} / {len(group)} ({rate:.1f}%)", ha="center")
    for limit in [-plots.EPIC_THRESHOLD, plots.EPIC_THRESHOLD]:
        ax.axhline(limit, ls=":", color="grey")
    ax.set(xlabel="GSE58477 Δβ", ylabel=f"{accession} Δβ", title="Filled points pass the primary screen")
    ax.legend()
    bars.set(
        xticks=[0, 1],
        xticklabels=["Test seeds", "Five-run PNA"],
        ylabel="Measured sites (%)",
        title="Share passing the screen",
        ylim=(0, 105),
    )
    fig.suptitle(
        f"{accession}   •   Test seeds and five-run PNA   •   |Δβ| ≥ {plots.EPIC_THRESHOLD:.2f}, P and FDR < 0.01, same direction",
        fontsize=15,
    )
    save(fig, out, "seed_and_PNA_support")


def validation_bundle(base):
    doc = pymupdf.open()
    toc = []

    def add(section, stem, label):
        with pymupdf.open(base / section / "plots" / f"{stem}.pdf") as page:
            toc.append([1, label, len(doc) + 1])
            doc.insert_pdf(page)

    group = "consensus_delta_beta"
    stem = "test_seeds_pna_external_support_composite_GSE124413"
    add(group, stem, f"Primary screen · |Δβ| ≥ {plots.EPIC_THRESHOLD:.2f}")
    add(group, "NIAPU_vs_PNA_top_k_measurable_GSE124413", "NIAPU and PNA by measurable rank")
    for key in [
        "external_overlap",
        "external_top_k",
        "external_venn",
        "within_criterion_top_k",
        "within_criterion_venn",
    ]:
        add(group, f"aml_seeds_niapu_pna_{key}_GSE124413", key.replace("_", " "))
    for cut in (0.10, 0.20, 0.30):
        if cut != plots.EPIC_THRESHOLD:
            add(group, f"{stem}_intersection_ge_{cut:.2f}", f"Sensitivity · |Δβ| ≥ {cut:.2f}")
    for key in [
        "external_methylation_cohort_distribution",
        "candidate_methylation_effects",
        "external_candidate_pca",
        "external_patient_heatmap",
    ]:
        add("external_delta_beta", key + "_GSE124413", key.replace("_", " "))
    doc.set_toc(toc)
    doc.save(base / "reports/AML_external_validation_GSE124413.pdf", garbage=4, deflate=True)


def bundle(base):
    validation_bundle(base)
    doc = pymupdf.open()
    toc = []

    def add(path, label):
        with pymupdf.open(path) as src:
            if len(src) > 1 and src.get_toc():
                toc.extend([[1, title, len(doc) + i] for _, title, i in src.get_toc()])
            else:
                toc.append([1, label, len(doc) + 1])
            doc.insert_pdf(src)

    add(base / "reports/AML_external_validation_GSE124413.pdf", "GSE124413 validation")
    add(base / "reports/GSE124413_genomic_expression.pdf", "Genomic context and expression")
    for path in sorted((base / "pna_cpg_overlap/plots").glob("PNA*.pdf")):
        add(path, "Discovery • " + path.stem.replace("_", " "))
    for path in sorted(
        (base / "model_comparisons/plots").glob("*.pdf"),
        key=lambda p: (p.name[0].isupper(), not p.name.startswith("PNA"), p.name),
    ):
        add(path, path.stem.replace("_", " "))
    doc.set_toc(toc)
    print(len(doc), "pages")
    doc.save(base / "reports/GSE124413_complete_external_validation.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    base = folder()
    compare(base)
    extra(base)
    bundle(base)
