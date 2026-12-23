"""GSE124413 genomic context and cross-cohort GSE15061 expression figures."""

import argparse, sys
import shutil
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
from scipy.stats import false_discovery_control
from replication_metrics import EXTERNAL, INTERNAL

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from post_evaluation_support.cross_cohort_pipeline import prepare_aml_expression
from post_evaluation_support.aml_cross_cohort_comparison import symbol_mapper, make_plot
from post_evaluation_support.expression_filter import expression_selected
from post_evaluation_support.expression_publication import context, STYLE
from post_evaluation_support.publication import save_publication

blue, orange, grey = "#12638c", "#c44c23", "#85919e"


def export(frame, path):
    frame.to_csv(path, sep="\t", na_rep="NA")


def publication_scatter(t, sig, out):
    """Match Supplementary Figure 12 using one point per screened CpG."""
    selected = sig.drop_duplicates(["CpG_ID", "gene"]).groupby("CpG_ID").agg(
        expression_log2FC=("logFC", "mean"),
        expression_genes_used=("gene", lambda genes: ";".join(sorted(genes))),
    )
    frame = t[[INTERNAL]].rename(columns={INTERNAL: "methylation_delta_beta"}).join(
        selected, validate="one_to_one"
    ).reset_index()
    points = frame.dropna(subset=["expression_log2FC"])
    points.to_csv(out / "data/plotted_cpgs.tsv", sep="\t", index=False)
    if points.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axis("off")
        ax.text(.5, .5, f"No qualifying GSE15061 expression results among {len(t)} CpGs",
                ha="center", va="center")
        save_publication(fig, out, "methylation_vs_expression")
        return
    make_plot(frame, None, out, annotation=out / "data/genomic_context.tsv",
              stem="methylation_vs_expression")


def plot_panel(out, title, t, ann, meta, beta, de, canonical, expr, patients, accession="GSE124413"):
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    ann = ann.loc[t.index].copy()
    ann["island"] = ann.Relation_to_UCSC_CpG_Island.fillna("Unspecified / open sea")
    export(ann.join(t), data / "genomic_context.tsv")
    context(
        ann, t.rename(columns={INTERNAL: "methylation_delta_beta"}), out, "AML",
        panel_label="candidate" if out.name == "selected" else title,
    )
    pairs = []
    for site, r in ann.fillna("").iterrows():
        for gene in set(r.UCSC_RefGene_Name.split(";")):
            if gene:
                pairs.append((site, gene, canonical(gene), t.loc[site, EXTERNAL]))
    m = pd.DataFrame(pairs, columns=["CpG_ID", "legacy_gene", "gene", "delta_beta"]).sort_values(
        ["CpG_ID", "gene"]
    )
    m = m.join(de, on="gene", validate="many_to_one")
    m["significant"] = expression_selected(m["P.Value"], m["adj.P.Val"])
    export(m.set_index("CpG_ID"), data / "GSE15061_expression_pairs.tsv")
    x = m.dropna(subset=["logFC"]).drop_duplicates(["CpG_ID", "gene"]).sort_values("logFC")
    genes = x.gene.unique()
    sig = x[x.significant]
    print(
        title,
        len(t),
        "CpGs",
        len(genes),
        "measured genes",
        sig.gene.nunique(),
        "significant",
        sig.gene.unique(),
        flush=True,
    )
    heading = f"{accession}  •  {title}  •  {len(t)} CpGs"

    def save(fig, name):
        save_publication(fig, out, name)

    fig, axes = plt.subplots(
        1, 2, figsize=(13, max(6, len(x) * 0.34 + 2)), sharey=True, layout="constrained"
    )
    y = np.arange(len(x))
    for ax, v, lo, hi, label in [
        (
            axes[0],
            x.delta_beta,
            t.loc[x.CpG_ID, "External_CI95_low"],
            t.loc[x.CpG_ID, "External_CI95_high"],
            f"{accession}   •   Δβ",
        ),
        (axes[1], x.logFC, x["CI.L"], x["CI.R"], "GSE15061   •   adjusted log₂ fold change"),
    ]:
        ax.axvline(0, color=grey, lw=1)
        colors = np.where(v > 0, orange, blue)
        ax.hlines(y, lo, hi, color=colors, lw=1.6)
        ax.scatter(v, y, c=colors, s=32, zorder=3)
        ax.grid(axis="y", alpha=0.14)
        ax.set_title(label, pad=12)
    axes[0].set_yticks(
        y, [f"{r.CpG_ID}   {r.gene}" + (" *" if r.significant else "") for r in x.itertuples()]
    )
    fig.suptitle(heading + "\nMethylation and expression effects in separate cohorts", fontsize=17)
    fig.supxlabel(
        "AML minus controls    •    Pointwise 95% intervals    •    * Expression P and genome-wide FDR < 0.01",
        fontsize=11,
    )
    save(fig, "paired_effects")
    publication_scatter(t, sig, out)
    fig, ax = plt.subplots(figsize=(12, max(6, len(genes) * 0.35 + 2)), layout="constrained")
    y = np.arange(len(genes))
    for label, offset, color in [("Non-leukemia", -0.17, blue), ("AML", 0.17, orange)]:
        values = expr.loc[genes, patients.index[patients.group.eq(label)]]
        b = ax.boxplot(
            values.values.T,
            positions=y + offset,
            widths=0.28,
            vert=False,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black"},
            manage_ticks=False,
        )
        for box in b["boxes"]:
            box.set_facecolor(color)
            box.set_alpha(0.75)
        ax.plot([], [], color=color, lw=6, label=f"{label} (n={values.shape[1]})")
    ax.set_yticks(y, genes)
    ax.set(
        xlabel="Quantile-normalized log₂ probe intensity, aggregated by gene",
        title=heading + "\nGSE15061 gene expression by patient group",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    save(fig, "gene_distributions")
    groups = [(0, "Normal donors"), (1, "AML donors")] if accession == "GSE63409" else [(0, "Normal marrow"), (1, "Childhood AML")]
    fig, axes = plt.subplots(
        1, len(groups), figsize=(10 if len(groups) == 1 else 16, 9), layout="constrained", squeeze=False
    )
    for ax, (label, name) in zip(axes.flat, groups):
        b = beta.loc[meta.index[meta.label.eq(label)], t.index]
        rho = b.corr("spearman")
        export(rho, data / f"spearman_{label}.tsv")
        export(b.notna().astype(int).T.dot(b.notna().astype(int)), data / f"pairwise_n_{label}.tsv")
        im = ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(t)), t.index, rotation=90, fontsize=9)
        ax.set_yticks(range(len(t)), t.index, fontsize=9)
        ax.set_title(f"{name} (n={len(b)})")
    fig.colorbar(im, ax=axes, label="Spearman ρ", shrink=0.7)
    fig.suptitle(
        heading + "\nWithin-group methylation correlations using pairwise observations", fontsize=16
    )
    save(fig, "co_methylation")


def export_genomic_context(base):
    """Publish the primary AML screen independently of legacy expression exports."""
    from post_evaluation_support.candidate_tables import run as export_candidates

    source = base / "genomic_expression/selected"
    panel = pd.read_table(source / "data/genomic_context.tsv", index_col="CpG_ID")
    screen = pd.read_table(base / "consensus_delta_beta/data/screen.tsv").CpG_ID
    if not panel.index.is_unique or set(panel.index) != set(screen):
        raise ValueError("Genomic context and primary AML screen CpGs differ")
    out = base / "genomic_context"
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)
    columns = ["UCSC_RefGene_Name", "CHR", "MAPINFO", "UCSC_RefGene_Group",
               "Relation_to_UCSC_CpG_Island", "Enhancer", "DHS"]
    export(panel[columns], data / "candidate_genomic_annotation.tsv")
    export(panel[columns + ["island"]], data / "annotation.tsv")
    export(panel[[INTERNAL, EXTERNAL]], data / "fixed_candidate_panel.tsv")
    export(panel[[INTERNAL]].rename(columns={INTERNAL: "methylation_delta_beta"}), data / "effects.tsv")
    for name in ("genomic_context.tsv", "reference_figure2_counts.tsv",
                 "candidate_gene_context_memberships.tsv"):
        shutil.copyfile(source / "data" / name, data / name)
    for ext in ("pdf", "svg", "png"):
        name = f"reference_figure2_genomic_context.{ext}"
        shutil.copyfile(source / "plots" / name, out / "plots" / name)
    export_candidates(out, "AML")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    render_context(args.folder.resolve() / "generated", "GSE124413", args.offline)


def render_context(base, accession, offline=False, rscript=None, refresh=False, *, replot=False):
    inputs = base / "consensus_delta_beta/data" if base.name == "generated" else base
    reports = base / "reports" if base.name == "generated" else base
    cache = base / ".accumulate_cache/expression"
    _, target, hgnc = prepare_aml_expression(cache, executable=rscript, offline=offline, refresh=refresh, replot=replot)
    data = target / "data"
    patients = pd.read_table(data / "GSE15061_sample_metadata.tsv", index_col="sample_id")
    expr = pd.read_table(data / "GSE15061_normalized_gene_expression.tsv.gz", index_col=0)
    de = pd.read_table(data / "all_genes_center_adjusted_limma.tsv", index_col="gene")
    design = pd.read_table(data / "design_center_adjusted.tsv", index_col=0)
    assert patients.group.value_counts().to_dict() == {
        "AML": 202,
        "Non-leukemia": 69,
    } and patients.index.equals(expr.columns)
    coefs = np.linalg.lstsq(design.values, expr.values.T, rcond=None)[0]
    np.testing.assert_allclose(
        pd.Series(coefs[design.columns.get_loc("groupAML")], index=expr.index).loc[de.index],
        de.logFC,
        atol=1e-9,
    )
    np.testing.assert_allclose(false_discovery_control(de["P.Value"]), de["adj.P.Val"], atol=1e-10)
    canonical = symbol_mapper(hgnc)
    meta = pd.read_table(
        base / f"external_delta_beta/data/external_samples_{accession}.tsv", index_col=0
    )
    beta = pd.read_table(
        inputs / ("ranked_donor_beta.tsv.gz" if accession == "GSE63409" else "ranked_epic_beta.tsv.gz"),
        index_col=0,
    ).loc[meta.index]
    table = pd.read_table(base / f"consensus_delta_beta/data/aml_seeds_niapu_pna_top_k_{accession}.tsv")
    p = table.group.eq("PNA prioritised")
    allp = table[p & table.measured].set_index("CpG_ID").sort_values(EXTERNAL, ascending=False)
    selected_ids = pd.read_table(inputs / "screen.tsv").CpG_ID
    if set(selected_ids) != set(allp.index[allp.within_criterion]):
        raise ValueError("Primary PNA screen and comparison table disagree")
    allp = allp.loc[allp.index.isin(selected_ids)]
    ann = pd.read_table(ROOT / "raw/GPL13534_probe_annotation.tsv", dtype=str, index_col="ID").loc[
        allp.index
    ]
    ann = ann.join(
        pd.read_table(
            ROOT.parent / "post_evaluation_support/resources/GPL13534_context.tsv.gz", index_col="ID"
        ),
        validate="one_to_one",
    )
    delta = beta[meta.label.eq(1)].mean() - beta[meta.label.eq(0)].mean()
    np.testing.assert_allclose(delta.loc[allp.index], allp[EXTERNAL], atol=1e-10)
    report = pymupdf.open()
    toc = []
    for folder, label, t in [
        ("selected", "screen-positive PNA", allp[allp.within_criterion]),
        ("pna_only", "PNA-only", allp[~allp.index.isin(table.loc[~p, "CpG_ID"])]),
    ]:
        if t.empty:
            continue
        out = base / "genomic_expression" / folder
        with plt.rc_context(STYLE):
            plot_panel(out, label, t, ann, meta, beta, de, canonical, expr, patients, accession)
        if folder == "selected" and accession == "GSE124413" and base.name == "generated":
            export_genomic_context(base)
        for stem in [
            "reference_figure2_genomic_context",
            "paired_effects",
            "methylation_vs_expression",
            "gene_distributions",
            "co_methylation",
        ]:
            with pymupdf.open(out / "plots" / f"{stem}.pdf") as page:
                toc.append([1, label + " • " + stem.replace("_", " "), len(report) + 1])
                report.insert_pdf(page)
    report.set_toc(toc)
    report.save(reports / f"{accession}_genomic_expression.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    main()
