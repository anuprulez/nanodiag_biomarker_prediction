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
                  ('summary', 'criterion_sensitivity', 'likely_positive_common_unique_cpgs',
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
