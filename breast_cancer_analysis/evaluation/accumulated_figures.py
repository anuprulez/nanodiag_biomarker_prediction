"""Five-run BC figures from the selected PNA panel."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from post_evaluation_support import analysis, publication
from post_evaluation_support.cross_cohort_pipeline import bc_expression_figures
from post_evaluation_support.plot_models_metrics_mean_std import render
from post_evaluation_support.selected_candidates import (classify, distribution, genomic_context,
    group_folder, consensus, validate_panel, group_run_plots)

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = Path(analysis.__file__).parent / 'resources'



def ensure_pna_tables(dataset, runs):
    """Refresh absent or outdated comparison tables before computing consensus."""
    from training_runs import comparison_run, archived_generated_root
    from train_gnn.model_settings import apply_model_settings

    suffix = 'PNA_' + dataset.name.removeprefix('data_')
    for run in runs:
        _, archived, available = comparison_run(dataset, run.name)
        if 'PNA' not in available:
            raise ValueError(f'{run.name} has no PNA model')
        config = apply_model_settings(archived, 'PNA')
        source = archived_generated_root(dataset, run, config, 'PNA')
        output = dataset/'generated/evaluation'/run.name
        tables = [output/f'{stem}_{suffix}.tsv' for stem in
                  ('summary', 'criterion_sensitivity', 'likely_positive_all_predictions', 'likely_positive_common_unique_cpgs',
                   'negative_common_unique_cpgs')]
        inputs = [run/'run.json', Path(config.p_arrays), ROOT/'evaluation/compare_predictions.py',
                  ROOT/'evaluation/results/shared_cpg_statistics.tsv',
                  ROOT/'evaluation/results/cpg_gene_beta_comparison.tsv',
                  *source.rglob('pred_likely_pos_bc_PNA.csv'), *source.rglob('pred_negatives_PNA.csv')]
        latest = max(p.stat().st_mtime_ns for p in inputs)
        if not all(p.is_file() and p.stat().st_mtime_ns >= latest for p in tables):
            print(f'Rebuilding PNA comparison for {run.name} from {source}')
            subprocess.run([sys.executable, str(ROOT/'evaluation/compare_predictions.py'),
                            '--data', str(dataset), '--config', str(run/'config.yaml'),
                            '--matrix', str(config.p_arrays), '--generated-dir', str(source),
                            '--output', str(output), '--model', 'PNA', '--tables-only'], check=True)
        print(f'{run.name} PNA tables: {output}')


def expression(group, cache, matrices, features, args):
    original, ometa, external, emeta = matrices
    work = cache/'expression'
    data = work/'data'
    data.mkdir(parents=True, exist_ok=True)
    original[features].to_csv(data/'original_candidate_beta.tsv.gz', sep='\t')
    ometa.to_csv(data/'original_patient_annotations.tsv', sep='\t')
    panel = pd.DataFrame({'CpG_ID': features})
    for matrix, metadata, key in [(original, ometa, 'Internal_delta_beta_BC_minus_healthy'),
                                  (external, emeta, 'Delta_beta_BC_minus_healthy')]:
        beta = matrix.loc[metadata.index, features]
        panel[key] = (beta[metadata.label == 1].mean() - beta[metadata.label == 0].mean()).to_numpy()
    panel.to_csv(data/'fixed_candidate_panel.tsv', sep='\t', index=False)
    annotation = panel[['CpG_ID']]
    for path in (ROOT/'evaluation/raw/GPL13534_probe_annotation.tsv', RESOURCES/'GPL13534_context.tsv.gz'):
        info = pd.read_csv(path, sep='\t', dtype=str).rename(columns={'ID':'CpG_ID'})
        annotation = annotation.merge(info.loc[info.CpG_ID.isin(features)], on='CpG_ID', validate='one_to_one')
    if len(annotation) != len(features):
        raise ValueError('Missing fixed-panel genomic annotations')
    annotation.to_csv(data/'candidate_genomic_annotation.tsv', sep='\t', index=False)
    bc_expression_figures(work, args.rscript, args.offline, args.refresh_expression, expected=features)
    result = work/'methylation_expression/cross_cohort_comparison'
    filename = f'all_{len(features)}_cross_cohort_CpGs.tsv'
    for folder in (result/'data', group/'data'):
        for old in folder.glob('all_*_cross_cohort_CpGs.tsv'):
            if old.name != filename:
                old.unlink()
    for part in ('data', 'plots'):
        shutil.copytree(result/part, group/part, dirs_exist_ok=True)
    for path in (result/'validation.json', result/'manifest.json', data/'fixed_candidate_panel.tsv',
                 data/'candidate_genomic_annotation.tsv', result/'REPORT.md'):
        shutil.copyfile(path, group/'data'/path.name)
    points = pd.read_csv(result/'data'/filename, sep='\t').dropna(subset=['TCGA_BRCA_log2FC'])
    points.to_csv(group/'data/plotted_cpgs.tsv', sep='\t', index=False)
    print(f'TCGA-BRCA: {len(points)} of {len(features)} fixed CpGs pass both expression thresholds')


def create_groups(config, runs, models, args):
    dataset = Path(config.p_base).resolve()
    output = dataset/'generated'
    group_run_plots(output, models)
    if all(set(models) <= set(json.loads((r/'run.json').read_text())['models']) for r in runs):
        group_folder(output, 'models_vs_metrics_mean_std')
        with plt.rc_context():
            render(ROOT.name, 'Breast Cancer', base=dataset, runs=runs, models=models)
    else:
        print('Mean ± SD heatmap skipped because selected models differ across runs')
    if 'PNA' not in models:
        return
    selected = consensus(output, dataset, runs)
    union_consensus(dataset, runs, selected, config.p_arrays)
    from pna_vs_niapu import run_analysis
    run_analysis(dataset, runs, config.p_arrays)
    features = selected.CpG_ID.tolist()
    cache = dataset/'generated/.accumulate_cache'
    cache.mkdir(exist_ok=True)
    matrices = analysis.get_matrices(ROOT, config, set(features), cache)
    original, ometa = matrices[:2]
    beta = original.loc[ometa.index, features]
    delta = beta[ometa.label == 1].mean() - beta[ometa.label == 0].mean()
    np.testing.assert_allclose(delta, selected.Internal_delta_beta, atol=1e-8, rtol=0)
    distribution(group_folder(output, 'external_delta_beta'), selected, *matrices[2:])
    settings = classify(group_folder(output, 'external_classification'), config, cache, matrices, features, root=ROOT, disease='BC')
    expression(group_folder(output, 'external_gene_expression_comparision'), cache, matrices, features, args)

    genomic_context(cache/'expression', output/'bc_genomic_context', features)
    from evaluation.independent_panel import compare
    compare(group_folder(output, 'independent_classification_gse52865'), cache, features, settings, args.offline)
    from pna_followup import run as compare_panels
    compare_panels(dataset, config)


def union_consensus(dataset, runs, intersection, matrix):
    """Select within each run before deduplicating by CpG across runs."""
    output = dataset/'generated'
    suffix = 'PNA_' + dataset.name.removeprefix('data_')
    rankings = pd.read_csv(dataset/'preprocessed/out_gene_rankings_bc_test.csv', sep=r'\s+',
                           names=['node', 'score', 'NIAPU_class'])
    manifest = pd.read_csv(dataset/'preprocessed/node_split_manifest_bc.csv')
    if set(rankings.node) != set(manifest.loc[manifest.split.eq('test'), 'feature_name']):
        raise ValueError('NIAPU test rankings disagree with the BC test split')
    rankings['CpG_ID'] = rankings.node.str.split('_').str[0]
    labels = rankings.set_index('node', verify_integrity=True).NIAPU_class
    lp = rankings.loc[rankings.NIAPU_class.eq(2)]
    frames = []
    predicted = set()
    for run in runs:
        source = output/'evaluation'/run.name/f'likely_positive_all_predictions_{suffix}.tsv'
        t = pd.read_table(source).rename(columns={
            'Internal_delta_beta_BC_minus_healthy': 'Internal_delta_beta',
            'Delta_beta_BC_minus_healthy': 'External_delta_beta'})
        predicted.update(t.loc[t.prediction_group.eq("likely_positive") & t.pred_labels.eq(2), "CpG_ID"])
        keep = (t.prediction_group.eq('likely_positive') & t.pred_labels.eq(2)
                & t.Matched_external_CpG.eq(True) & t.External_testable.eq(True)
                & t.External_delta_beta.abs().ge(.30) & t.External_p_value.lt(.01)
                & t.External_FDR.lt(.01) & (t.Internal_delta_beta * t.External_delta_beta).gt(0))
        frames.append(t.loc[keep].assign(run=run.name))
    rows = pd.concat(frames, ignore_index=True)
    rows['NIAPU_class'] = rows.test_gene_names.map(labels)
    if not rows.NIAPU_class.eq(rows.labels).all():
        raise ValueError('NIAPU rankings disagree with archived node labels')
    grouped = rows.groupby('CpG_ID')
    fields = ['Internal_delta_beta', 'External_delta_beta', 'External_p_value', 'External_FDR']
    if grouped[fields].nunique().gt(1).any().any():
        raise ValueError('Conflicting cohort statistics for one CpG')
    sites = grouped[fields].first()
    sites['PNA_nodes'] = grouped.test_gene_names.agg(lambda names: '|'.join(sorted(set(names))))
    columns = [run.name for run in runs]
    sites[columns] = pd.crosstab(rows.CpG_ID, rows.run).reindex(columns=columns, fill_value=0).gt(0)
    sites['n_runs'] = sites[columns].sum(axis=1)
    if set(sites.index[sites.n_runs.eq(len(runs))]) != set(intersection.CpG_ID):
        raise ValueError('Union membership disagrees with the five-run consensus')
    sites['NIAPU_LP_nodes'] = lp.groupby('CpG_ID').node.agg('|'.join).reindex(sites.index).fillna('')
    sites['NIAPU_LP'] = sites.NIAPU_LP_nodes.ne('')
    sites['same_node_LP'] = sites.index.isin(rows.loc[rows.NIAPU_class.eq(2), 'CpG_ID'])
    sites = sites.sort_values('External_delta_beta', ascending=False)
    group = group_folder(output, 'union_runs_consensus')
    rows.to_csv(group/'data/passing_nodes.tsv', sep='\t', index=False)
    sites.to_csv(group/'data/union_cpgs.tsv', sep='\t')
    comparison = pd.DataFrame(index=sites.index.union(pd.Index(lp.CpG_ID.unique(), name='CpG_ID')))
    comparison['PNA_stringent_union'] = comparison.index.isin(sites.index)
    comparison['NIAPU_LP'] = comparison.index.isin(lp.CpG_ID)
    comparison.to_csv(group/'data/niapu_lp_comparison.tsv', sep='\t')
    print(f'{len(sites)} unique PNA sites, {sites.NIAPU_LP.sum()} also NIAPU LP, '
          f'{sites.same_node_LP.sum()} on the same node')
    plot_union(sites, columns, group/'plots')
    external_lp_support(dataset, matrix, group, predicted, lp, sites, suffix)


def plot_union(sites, columns, plots):
    y = np.arange(len(sites))
    fig, (ax, grid, status) = plt.subplots(1, 3, figsize=(11, 3+.265*len(y)),
        sharey=True, gridspec_kw={'width_ratios': [6, 2, 1.2]})
    fig.subplots_adjust(left=.14, right=.97, top=.855, bottom=.08, wspace=.06)
    fig.text(.05, .96, f'Breast cancer  |  {len(sites)} unique PNA likely-positive CpGs',
             fontsize=17, weight='bold')
    fig.text(.05, .932, f'Pass in ≥1 of {len(columns)} runs   •   |External Δβ| ≥ 0.30, P < 0.01, FDR < 0.01, same nonzero direction')
    fig.text(.05, .907, f'{sites.n_runs.eq(len(columns)).sum()} pass in every run   •   '
             f'{sites.NIAPU_LP.sum()} also labeled LP by NIAPU   •   {len(sites)-sites.NIAPU_LP.sum()} outside NIAPU LP')
    for axis in (ax, grid, status):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelsize=9)
        for i in y[::2]:
            axis.axhspan(i-.5, i+.5, color='#f1f5f8', zorder=0)
    ax.set_yticks(y, sites.index)
    ax.set_ylim(len(y)-.5, -.5)
    ax.axvline(0, color='#667788', lw=1)
    for x in (-.3, .3):
        ax.axvline(x, color='#9caaba', ls='--', lw=.9)
    ax.hlines(y, sites.Internal_delta_beta, sites.External_delta_beta, color='#98aabc', lw=2)
    ax.scatter(sites.Internal_delta_beta, y, color='#23639b', label='Original cohort', zorder=3)
    ax.scatter(sites.External_delta_beta, y, color='#c45123', marker='D', label='External cohort', zorder=4)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1), frameon=False, ncol=2)
    ax.set_xlabel('Δβ  (breast cancer − healthy controls)')
    grid.set_xticks(range(len(columns)), [c.removeprefix('run') for c in columns])
    grid.xaxis.tick_top()
    grid.set_xlim(-.5, len(columns)-.5)
    grid.set_title('Passing runs', fontsize=10)
    for j, col in enumerate(columns):
        grid.scatter([j]*len(y), y, c=np.where(sites[col], '#294d70', '#dce3e9'), s=32)
    status.set_xticks([])
    status.set_title('NIAPU test LP', fontsize=10)
    for i, match in enumerate(sites.NIAPU_LP):
        status.text(.5, i, 'Yes' if match else 'No', ha='center', va='center',
                    color='#007563' if match else '#94331a', weight='bold', fontsize=9)
    fig.text(.05, .02, 'Dark dots mark passing runs. NIAPU LP means at least one test node for the CpG has NIAPU class 2.', fontsize=9)
    for ext in ('pdf', 'png'):
        fig.savefig(plots/f'PNA_union_delta_beta.{ext}', dpi=220)
    plt.close(fig)


def external_lp_support(dataset, matrix, group, predicted, lp, sites, suffix):
    """Compare two independently selected LP lists with one external test universe."""
    from compare_predictions import internal_statistics
    from replication_metrics import (INTERNAL, EXTERNAL, external_inference,
                                     annotate_candidates, agreement_metrics, validation_plots)

    universe = external_inference(pd.read_table(ROOT/'evaluation/results/shared_cpg_statistics.tsv'))
    niapu = set(lp.CpG_ID)
    # Use the same verified original matrix for both lists, including PNA-only sites.
    nodes = pd.read_csv(dataset/'preprocessed/out_genes_bc.csv', sep=r'\s+', header=None,
                        usecols=[1], names=['test_gene_names'])
    nodes = nodes[nodes.test_gene_names.str.split('_').str[0].isin(predicted | niapu)]
    original = internal_statistics([nodes], dataset/'preprocessed/combined_pos_neg_signals_bc.csv', matrix)
    if set(original.CpG_ID) != predicted | niapu:
        raise ValueError('Missing LP CpGs in the original cohort')
    paired = original.merge(universe, on='CpG_ID', how='left', validate='one_to_one')
    paired = annotate_candidates(paired, effect_threshold=.30, fdr_threshold=.01, p_value_threshold=.01)
    filename = f'delta_beta_original_vs_external_abs_external_ge_0.30_{suffix}'
    summaries = []
    for method, ids, title, color in [
            ('PNA', predicted, 'PNA likely-positive union across five runs', '#dd8452'),
            ('NIAPU', niapu, 'NIAPU test-set likely-positive labels', '#298879')]:
        table = paired[paired.CpG_ID.isin(ids)].sort_values('CpG_ID')
        matched = table[np.isfinite(table[EXTERNAL]) & np.isfinite(table[INTERNAL])]
        passing = matched[matched.Meets_exploratory_criterion]
        if method == 'PNA' and set(passing.CpG_ID) != set(sites.index):
            raise ValueError('Recomputed external support differs from PNA run tables')
        x, y = matched[INTERNAL], matched[EXTERNAL]
        summary = dict(method=method, split='test', unique_lp_cpgs=len(table), plotted_unique_cpgs=len(matched),
                       pearson_r=x.corr(y), spearman_r=x.corr(y, method='spearman'),
                       **agreement_metrics(matched))
        summaries.append(summary)
        data = group/'data'/method
        plots = group/'plots'/method
        data.mkdir(exist_ok=True)
        plots.mkdir(exist_ok=True)
        table.to_csv(data/'all_lp.tsv', sep='\t', index=False)
        matched.to_csv(data/'external_matches.tsv', sep='\t', index=False)
        passing.to_csv(data/'stringent_lp.tsv', sep='\t', index=False)
        fig = validation_plots({'LP': matched}, [summary], [('LP', f'{method} LP', '', color)],
                               'Original cohort', publication=True)
        fig.set_size_inches(29, 11)
        fig.suptitle(f'{title}  |  {len(passing)} of {len(matched):,} matched CpGs pass\n'
                     'External |Δβ| ≥ 0.30, P < 0.01, FDR < 0.01, same nonzero direction',
                     fontsize=29)
        for ext in ('pdf', 'png'):
            fig.savefig(plots/f'{filename}.{ext}', dpi=160)
        plt.close(fig)
        print(f'{method}: {len(passing)}/{len(matched)} matched LP sites pass -> {plots}/{filename}.pdf')
    pd.DataFrame(summaries).to_csv(group/'data/external_support_summary.tsv', sep='\t', index=False)
