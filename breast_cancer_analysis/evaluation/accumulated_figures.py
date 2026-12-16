"""Five-run BC figures. Keep the current consensus separate from frozen cohorts."""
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
from reviewer_records import write_json

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = Path(analysis.__file__).parent / 'resources'


def group_folder(output, name):
    """Create the data and plot directories directly under generated/name."""
    group = output / name
    for part in ('data', 'plots'):
        (group / part).mkdir(parents=True, exist_ok=True)
    print(f'{name} data: {group / "data"}')
    print(f'{name} plots: {group / "plots"}')
    return group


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


def consensus(output, dataset, runs):
    group = group_folder(output, 'consensus_delta_beta')
    suffix = 'PNA_' + dataset.name.removeprefix('data_')
    evaluation = output/'evaluation_summary'
    included = json.loads((evaluation/f'included_runs_{suffix}.json').read_text())
    overlap = json.loads((output/'data/PNA_likely_positive_cpg_overlap.json').read_text())
    expected = [r.name for r in runs]
    if included['runs'] != expected or [r['run'] for r in overlap['included_runs']] != expected:
        raise ValueError('The Venn diagram and external comparison must use the same five runs')
    for part in ('data', 'plots'):
        for p in (output/part).glob('PNA_likely_positive_cpg_*'):
            shutil.copyfile(p, group/part/p.name)
    # Keep flat paths used by earlier post-evaluation scripts, and also expose
    # the evaluation files through a data/plots split.
    for p in sorted(evaluation.iterdir()):
        if not p.is_file():
            continue
        part = 'plots' if p.suffix in ('.pdf', '.png', '.svg') else 'data'
        index = evaluation/part/p.name
        index.parent.mkdir(exist_ok=True)
        if not index.exists() and not index.is_symlink():
            index.symlink_to(Path('..') / p.name)
        if p.stem.endswith('_' + suffix):
            shutil.copyfile(p, group/part/p.name)
    panel = pd.read_csv(group/'data'/f'likely_positive_within_criterion_abs_external_ge_0.30_{suffix}.tsv',
                        sep='\t')
    validate_panel(panel)
    verified, _, internal, external = analysis.load_panel(dataset, 'BC', None)
    if set(verified.CpG_ID) != set(panel.CpG_ID):
        raise ValueError('Candidate export differs from the five-run selection')
    for key, column in [('Internal_delta_beta', internal), ('External_delta_beta', external),
                        ('External_p_value','External_p_value'), ('External_FDR','External_FDR')]:
        np.testing.assert_allclose(panel[key], panel.CpG_ID.map(verified.set_index('CpG_ID')[column]),
                                   rtol=1e-10, atol=0)
    print(f"Consensus: {overlap['common_to_all_runs']} CpGs in all five runs, "
          f"{len(panel)} pass the external criterion")
    return panel


def validate_panel(panel):
    keep = (panel.n_runs.eq(5) & panel.External_delta_beta.abs().ge(.30)
            & panel.External_p_value.lt(.01) & panel.External_FDR.lt(.01)
            & (panel.External_delta_beta * panel.Internal_delta_beta).gt(0))
    if panel.empty or panel.CpG_ID.duplicated().any() or not keep.all():
        raise ValueError('Invalid five-run external criterion table')


def distribution(group, selected, external, meta):
    ids = selected.CpG_ID.tolist()
    beta = external.loc[meta.index, ids]
    delta = beta[meta.label == 1].mean() - beta[meta.label == 0].mean()
    np.testing.assert_allclose(delta, selected.External_delta_beta, atol=1e-8, rtol=0)
    selected.to_csv(group/'data/selected_cpgs.tsv', sep='\t', index=False)
    beta.to_csv(group/'data/external_beta.tsv.gz', sep='\t')
    meta[['series', 'label']].to_csv(group/'data/external_samples.tsv', sep='\t')
    fig = publication.external_distribution_figure(selected, beta, meta, 'BC')
    publication.save_publication(fig, group, 'external_methylation_cohort_distribution')


def classify(group, config, cache, matrices, features):
    import joblib
    from sklearn.model_selection import StratifiedKFold
    from post_evaluation_support import candidate_comparison, classifiers, foundations

    original, ometa, external, emeta = matrices
    (cache/'models').mkdir(exist_ok=True)
    panel = 'candidates_only'
    foundation, settings, _ = foundations.foundation_predictions(
        ROOT, config, *matrices, {panel: features}, cache, 'BC')
    y = ometa.label.to_numpy(int)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=analysis.RANDOM_SEED).split(original, y))
    rows = []
    for model in ('Random Forest', 'XGBoost'):
        print(f'{model}: five original-patient folds and external transfer, {len(features)} fixed CpGs')
        x = original[features]
        probs = np.full(len(y), np.nan)
        fold = np.zeros(len(y), dtype=int)
        for k, (train, test) in enumerate(folds, 1):
            fitted = classifiers.fit_patient_model(model, x.iloc[train], y[train])
            probs[test] = fitted.predict_proba(x.iloc[test])[:, 1]
            fold[test] = k
        fitted = classifiers.fit_patient_model(model, x, y)
        suffix = 'random_forest' if model == 'Random Forest' else 'xgboost'
        joblib.dump(fitted, cache/'models'/f'{panel}_{suffix}.joblib', compress=3)
        transfer = fitted.predict_proba(external[features])[:, 1]
        for cohort, meta, values, splits in [('original_patient_CV', ometa, probs, fold),
                ('external_transfer_selected_cohort', emeta, transfer, np.zeros(len(emeta), int))]:
            rows.append(pd.DataFrame(dict(sample_id=meta.index, panel=panel, model=model,
                cohort=cohort, label=meta.label.to_numpy(), probability=values,
                predicted_label_at_0_5=(values >= .5).astype(int), fold=splits, series=meta.series.to_numpy())))
    predictions = pd.concat([foundation, *rows], ignore_index=True)
    if predictions.duplicated(['cohort', 'model', 'sample_id']).any() or not predictions.probability.between(0, 1).all():
        raise ValueError('Duplicate patient predictions or invalid probabilities')
    metrics = []
    for (model, cohort), frame in predictions.groupby(['model', 'cohort']):
        meta = ometa if cohort == 'original_patient_CV' else emeta
        ordered = frame.set_index('sample_id').loc[meta.index]
        np.testing.assert_array_equal(ordered.label, meta.label)
        np.testing.assert_array_equal(ordered.fold, fold if meta is ometa else np.zeros(len(meta)))
        metrics.append(dict(model=model, cohort=cohort, n_features=len(features), n_patients=len(meta),
                            **classifiers.classification_metrics(ordered.label, ordered.probability)))
    original[features].to_csv(group/'data/original_candidate_beta.tsv.gz', sep='\t')
    ometa.to_csv(group/'data/original_patient_annotations.tsv', sep='\t')
    predictions.to_csv(group/'data/candidate_cohort_predictions.tsv', sep='\t', index=False)
    pd.DataFrame(metrics).to_csv(group/'data/candidate_cohort_performance.tsv', sep='\t', index=False)
    write_json(group/'data/methods.json', dict(seed=analysis.RANDOM_SEED, folds=5,
               features=features, foundation=settings, threshold=0.5,
               limitation='Five-run panel selected using external information. External disease and study are confounded.'))
    with plt.rc_context(publication.STYLE):
        fig = candidate_comparison.cohort_confusion_figure(
            predictions, 'BC', f'Breast cancer: {len(features)} candidate CpGs')
        publication.save_publication(fig, group, 'candidate_cohort_confusion_matrices')
    return settings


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


def group_run_plots(output, models):
    groups = {
        'probe_degree_by_soft_label': ('degree_per_soft_label.csv', 'degree_per_soft_label.*'),
    }
    if 'PNA' in models:
        groups['pna_cpg_overlap'] = ('PNA_likely_positive_cpg_*', 'PNA_likely_positive_cpg_overlap_*')
    gnns = ['GCN', 'GATv2', 'GraphSAGE', 'GraphTransformer', 'PNA']
    if set(gnns).issubset(models):
        groups['training_validation_accuracy'] = (
            [f'{model}_{split}_acc_mean_std.csv' for model in gnns for split in ('tr', 'val')],
            'GNN_accuracy_mean_std_composite*')
    for name, patterns in groups.items():
        for part, pattern in zip(('data', 'plots'), patterns):
            target = output/name/part
            target.mkdir(parents=True, exist_ok=True)
            for glob in pattern if isinstance(pattern, list) else [pattern]:
                paths = list((output/part).glob(glob))
                if not paths:
                    raise FileNotFoundError(output/part/glob)
                for path in paths:
                    shutil.copyfile(path, target/path.name)


def genomic_context(source, group, expected):
    from post_evaluation_support.expression_publication import inputs, context
    annotation, effects, _ = inputs(source, 'BC', count=len(expected))
    if set(annotation.index) != set(expected) or not effects.index.equals(annotation.index):
        raise ValueError(f'Genomic context does not match the fixed BC panel')
    (group/'data').mkdir(parents=True, exist_ok=True)
    (group/'plots').mkdir(exist_ok=True)
    annotation.to_csv(group/'data/annotation.tsv', sep='\t')
    effects[['methylation_delta_beta']].to_csv(group/'data/effects.tsv', sep='\t')
    context(annotation, effects, group, 'Breast cancer')
    from post_evaluation_support.candidate_tables import run as export_candidates
    for name in ('fixed_candidate_panel.tsv', 'candidate_genomic_annotation.tsv'):
        shutil.copyfile(source/'data'/name, group/'data'/name)
    export_candidates(group, 'BC')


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
    distribution(group_folder(output, 'external_delta_beta'), selected, *matrices[2:])
    settings = classify(group_folder(output, 'external_classification'), config, cache, matrices, features)
    expression(group_folder(output, 'external_gene_expression_comparision'), cache, matrices, features, args)

    genomic_context(cache/'expression', output/'bc_genomic_context', features)
    from evaluation.independent_panel import compare
    compare(group_folder(output, 'independent_classification_gse52865'), cache, features, settings, args.offline)
