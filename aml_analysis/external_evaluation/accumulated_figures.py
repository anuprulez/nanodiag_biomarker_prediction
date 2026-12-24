"""Five-run AML candidate reports under the dataset's generated directory."""
from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
import pandas as pd

from post_evaluation_support import analysis, classifiers
from post_evaluation_support.cross_cohort_pipeline import aml_expression_figures
from post_evaluation_support.expression_resources import download
from post_evaluation_support.plot_models_metrics_mean_std import render
from post_evaluation_support.selected_candidates import (
    classify, consensus, distribution, genomic_context, group_folder,
)

ROOT = Path(__file__).resolve().parents[1]


def evaluation_runs(output, models):
    """Allow a full set of archived evaluation tables when training files are absent."""
    runs = sorted((p for p in (output/'evaluation').glob('run*')
                   if p.is_dir() and p.name[3:].isdigit()), key=lambda p: int(p.name[3:]))
    suffix = 'PNA_' + output.parent.name.removeprefix('data_')
    required = ('summary','criterion_sensitivity','likely_positive_common_unique_cpgs',
                'negative_common_unique_cpgs','likely_positive_all_predictions')
    if len(runs) != 5 or 'PNA' not in models or not all(
            (run/f'{stem}_{suffix}.tsv').is_file() for run in runs for stem in required):
        raise FileNotFoundError(f'{output}: no completed training archives or complete five-run PNA evaluation')
    return runs


def training_summary(dataset, runs, models):
    from pipeline_support.training_runs import archived_training_outputs

    if len(runs) >= 2 and all(set(models) <= set(json.loads((r/'run.json').read_text())['models']) for r in runs):
        import matplotlib.pyplot as plt
        with plt.rc_context({'axes.grid': False}):
            render(ROOT.name, 'AML', base=dataset, runs=runs, models=models, find_outputs=archived_training_outputs)
        print(f'AML heatmap rebuilt from {[r.name for r in runs]}', flush=True)


def create_groups(config, runs, models, args):
    dataset = Path(config.p_base).resolve()
    output = dataset/'generated'
    if 'PNA' not in models:
        return
    from validate_gse124413 import run
    from gse124413_context import render_context
    from epic_report import compare, extra, bundle

    # Preserve the five-run membership audit and the standard summary exports.
    panel = consensus(output, dataset, runs, 'AML')
    import independent_classification as independent
    base = run(config, offline=args.offline)
    selected = pd.read_table(base/'consensus_delta_beta/data/screen.tsv')
    if set(panel.CpG_ID) != set(selected.CpG_ID):
        raise ValueError('Five-run summary and GSE124413 panel differ')
    if getattr(args, "replot", False):
        independent.render_predictions(output / "independent_classification",
                                       independent.discovery_panel(config))
    else:
        independent.run(config, offline=args.offline)
    render_context(base, 'GSE124413', args.offline, args.rscript, args.refresh_expression, replot=args.replot)
    # The legacy expression export requires a separate 464-control discovery cohort.
    if not args.replot and config.get('dataset_id') != 'AML_GSE58477':
        publication_groups(config, base, args)
    compare(base)
    extra(base)
    bundle(base)


def publication_groups(config, base, args):
    """Export the three manuscript groups using the primary GSE124413 panel."""
    output = base if base.name == 'generated' else base.parent
    source = base / 'external_delta_beta'
    selected = pd.read_table(source / 'data/selected_cpgs_GSE124413.tsv')
    features = selected.CpG_ID.tolist()
    if set(features) != set(pd.read_table(base / 'consensus_delta_beta/data/screen.tsv').CpG_ID):
        raise ValueError('Methylation and primary screen CpGs differ')
    work = base / '.accumulate_cache/expression'
    data = work / 'data'
    data.mkdir(parents=True, exist_ok=True)
    original = analysis.read_original(config.p_arrays, set(features))[features]
    meta = analysis.original_metadata(config, original)
    original.to_csv(data/'original_candidate_beta.tsv.gz', sep='\t')
    meta.to_csv(data/'original_patient_annotations.tsv', sep='\t', index_label='sample_id')
    fixed = selected[['CpG_ID', 'Internal_delta_beta_AML_minus_healthy', 'Delta_beta_AML_minus_healthy']]
    fixed.to_csv(data/'fixed_candidate_panel.tsv', sep='\t', index=False)
    ann = pd.read_table(base/'genomic_expression/selected/data/genomic_context.tsv', dtype=str)
    cols = ['CpG_ID','UCSC_RefGene_Name','CHR','MAPINFO','UCSC_RefGene_Group',
            'Relation_to_UCSC_CpG_Island','Enhancer','DHS']
    ann.set_index('CpG_ID').loc[features,cols[1:]].to_csv(data/'candidate_genomic_annotation.tsv', sep='\t')
    aml_expression_figures(work, args.rscript, args.offline, False, replot=args.replot)
    result = work/'methylation_expression/cross_cohort_comparison'
    expr = group_folder(output, 'external_gene_expression_comparison')
    for path in (result/'plots').iterdir():
        if path.is_file():
            shutil.copyfile(path, expr/'plots'/path.name)
    for path in (result/'data').glob('*.tsv'):
        if path.name.startswith(('all_genes_', 'GPL570_', 'GSE15061_', 'design_', 'group_by_center')):
            continue
        if path.name.startswith('all_') and path.name.endswith('_cross_cohort_CpGs.tsv') and path.name != f'all_{len(features)}_cross_cohort_CpGs.tsv':
            continue
        shutil.copyfile(path, expr/'data'/path.name)
    for path in (result/'validation.json',result/'manifest.json',result/'REPORT.md',
                 data/'candidate_genomic_annotation.tsv',data/'fixed_candidate_panel.tsv'):
        shutil.copyfile(path, expr/'data'/path.name)
    points = pd.read_table(result/'data'/f'all_{len(features)}_cross_cohort_CpGs.tsv')
    points.dropna(subset=['expression_log2FC']).to_csv(expr/'data/plotted_cpgs.tsv', sep='\t', index=False)
    genomic_context(work, output/'aml_genomic_context', features, disease='AML')
    dist = group_folder(output, 'external_delta_beta')
    if not dist.samefile(source):
        shutil.copytree(source, dist, dirs_exist_ok=True)
    beta = pd.read_table(source/'data/external_beta_GSE124413.tsv.gz', index_col=0)
    external_meta = pd.read_table(source/'data/external_samples_GSE124413.tsv', index_col=0)
    distribution(dist, selected, beta, external_meta, disease='AML')
    combine_publication_groups(output, len(features))


def combine_publication_groups(output, count):
    import pymupdf
    dist = output / 'external_delta_beta/plots'
    pages = [
        output / 'aml_genomic_context/plots/reference_figure2_genomic_context.pdf',
        dist / 'external_methylation_cohort_distribution.pdf',
        dist / 'external_methylation_cohort_distribution_GSE124413.pdf',
        dist / 'candidate_methylation_effects_GSE124413.pdf',
        dist / 'external_candidate_pca_GSE124413.pdf',
        dist / 'external_patient_heatmap_GSE124413.pdf',
        output / f'external_gene_expression_comparison/plots/AML_{count}_CpGs_methylation_vs_GSE15061_expression.pdf',
    ]
    with pymupdf.open() as report:
        toc = []
        for path in pages:
            with pymupdf.open(path) as source:
                toc.append([1, path.stem.replace('_', ' '), len(report) + 1])
                report.insert_pdf(source)
        report.set_toc(toc)
        report.save(output/'AML_context_methylation_expression.pdf', garbage=4, deflate=True)
