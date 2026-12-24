"""Render only donor-level methylation results and independently annotated expression."""

from pathlib import Path
import pymupdf
import pandas as pd
import aml_validation_plots as plots
from post_evaluation_support import analysis
from gse63409 import SERIES, BASE, read_beta
from plot_measurable_top_k import render
from gse124413_context import render_context


def bundle(paths, target):
    with pymupdf.open() as report:
        toc = []
        for path in paths:
            with pymupdf.open(path) as src:
                toc.append([1, path.stem.replace("_", " "), len(report) + 1])
                report.insert_pdf(src)
        report.set_toc(toc)
        report.save(target, garbage=4, deflate=True)


def report(config, base, panel, stats):
    stats.to_csv(base / "ranked_donor_statistics.tsv", sep="\t", index=False)
    beta, meta = read_beta(BASE / "raw", set(stats.CpG_ID))
    beta.to_csv(base / "ranked_donor_beta.tsv.gz", sep="\t")
    sites = panel.CpG_ID.tolist()
    original = analysis.read_original(config.p_arrays, set(sites))[sites]
    ometa = analysis.original_metadata(config, original)
    plots.render_validation(
        config,
        panel,
        beta[sites],
        meta,
        generated=base,
        reference=stats,
        accession=SERIES,
    )
    plots.panel_plots(
        original,
        ometa,
        beta[sites],
        meta,
        panel.copy(),
        base / "external_delta_beta",
        SERIES,
    )
    render(base / "consensus_delta_beta", SERIES)
    files = [
        p
        for section in ["consensus_delta_beta", "external_delta_beta"]
        for p in sorted((base / section / "plots").glob("*.pdf"))
    ]
    bundle(files, base / "AML_external_validation_GSE63409.pdf")
    render_context(base, SERIES, offline=True, replot=True)


def comparisons(base):
    from epic_comparisons import compare
    from epic_report import extra
    from gse63409 import RESULTS

    compare(base, donor_reference=pd.read_table(RESULTS / "shared_cpg_statistics.tsv"))
    extra(base)
    files = [
        base / "AML_external_validation_GSE63409.pdf",
        base / "GSE63409_genomic_expression.pdf",
    ]
    files += sorted((base.parent / "pna_cpg_overlap/plots").glob("*.pdf"))
    files += sorted((base / "model_comparisons/plots").glob("*.pdf"))
    bundle(files, base / "GSE63409_complete_external_validation.pdf")
