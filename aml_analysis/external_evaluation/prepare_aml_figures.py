"""Replot a completed GSE124413 analysis offline and collect manuscript panels."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
import pymupdf

from gse124413_context import render_context
from epic_report import bundle
from post_evaluation_support.selected_candidates import distribution


def prepare(base):
    render_context(base, "GSE124413", offline=True, replot=True)
    dist = base / "external_delta_beta"
    data = dist / "data"
    selected = pd.read_table(data / "selected_cpgs_GSE124413.tsv")
    panel = pd.read_table(base / "genomic_expression/selected/data/genomic_context.tsv")
    if set(selected.CpG_ID) != set(panel.CpG_ID):
        raise ValueError("Selected methylation and expression panels differ")
    distribution(dist, selected,
                 pd.read_table(data / "external_beta_GSE124413.tsv.gz", index_col=0),
                 pd.read_table(data / "external_samples_GSE124413.tsv", index_col=0),
                 disease="AML")
    bundle(base)
    reports = base / "reports"
    xai = "xai/run1/PNA/LP/plots/"
    panels = [
        ("Model metrics", "models_vs_metrics_mean_std/plots/Models_vs_metrics_mean_std"),
        ("PNA feature space", "umap/run1/PNA/plots/niapu_umap_comparison"),
        ("PNA external support", "reports/AML_external_validation_GSE124413"),
        ("External methylation", "external_delta_beta/plots/external_methylation_cohort_distribution"),
        ("PNA explanation 7980", xai + "XAI_combined_node_7980_PNA"),
        ("Feature importance", xai + "Feature_importance_violin_node_7980_edges_9913451_epo_200_PNA"),
        ("PNA explanation 8693", xai + "XAI_combined_node_8693_PNA"),
        ("Accuracy", "training_validation_accuracy/plots/GNN_accuracy_mean_std_composite"),
        ("PNA overlap", "pna_cpg_overlap/plots/PNA_likely_positive_cpg_overlap_venn"),
        ("Expression and methylation", "genomic_expression/selected/plots/methylation_vs_expression"),
        ("Genomic context", "genomic_expression/selected/plots/reference_figure2_genomic_context"),
        ("Independent classification", "independent_classification/plots/GSE63409_CV_confusion_matrices"),
        ("Test CpGs", "model_comparisons/plots/PNA_delta_beta_0.20"),
    ]
    with pymupdf.open() as doc:
        toc = []
        for label, stem in panels:
            with pymupdf.open(base / (stem + ".pdf")) as source:
                toc.append([1, label, len(doc) + 1])
                doc.insert_pdf(source, to_page=0 if stem.startswith("reports/") else -1)
        doc.set_toc(toc)
        doc.save(reports / "AML_publication_figures.pdf", garbage=4, deflate=True)
    inventory = reports / "plot_inventory.tsv"
    if inventory.exists():
        records = pd.read_table(inventory, index_col=0)
        for folder in (reports, dist / "plots", base / "genomic_expression/selected/plots"):
            for path in folder.glob("*"):
                if path.suffix in {".pdf", ".png", ".svg"}:
                    records.loc[str(path.relative_to(base))] = [
                        path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()]
        records.sort_index().to_csv(inventory, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder.resolve() / "generated")
