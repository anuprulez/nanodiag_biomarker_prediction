"""Patient classification and visualisation of the verified five-run panel."""
import shutil
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import analysis, publication
from experiment_records import write_json


def disease_name(disease):
    return 'Breast cancer' if disease == 'BC' else disease


def distribution(group, selected, external, meta, disease='BC'):
    ids = selected.CpG_ID.tolist()
    beta = external.loc[meta.index, ids]
    delta = beta[meta.label == 1].mean() - beta[meta.label == 0].mean()
    np.testing.assert_allclose(delta, selected.External_delta_beta, atol=1e-8, rtol=0)
    selected.to_csv(group/'data/selected_cpgs.tsv', sep='\t', index=False)
    beta.to_csv(group/'data/external_beta.tsv.gz', sep='\t')
    meta[['series', 'label']].to_csv(group/'data/external_samples.tsv', sep='\t')
    plot_distribution(group, selected, beta, meta, disease)


def plot_distribution(group, selected, beta, meta, disease):
    if disease == 'BC' and set(meta.series) == {'TCGA-BRCA'}:
        publication.save_tcga_distributions(group, selected, beta, meta)
    panel = selected
    if disease == 'BC':
        panel = selected.sort_values('External_delta_beta', key=lambda values: values.abs(),
                                     ascending=False, kind='stable').head(20)
    fig = publication.external_distribution_figure(panel, beta, meta, disease, group_label='prioritised')
    if len(panel) < len(selected):
        fig.suptitle('Breast cancer · Top 20 CpGs by absolute external Δβ', fontsize=20, y=.99)
    publication.save_publication(fig, group, 'external_methylation_cohort_distribution')


def classify(group, config, cache, matrices, features, *, root, disease, render_plot=True):
    import joblib
    from sklearn.model_selection import StratifiedKFold
    from post_evaluation_support import candidate_comparison, classifiers, foundations

    original, ometa, external, emeta = matrices
    (cache/'models').mkdir(exist_ok=True)
    panel = 'candidates_only'
    foundation, settings, _ = foundations.foundation_predictions(
        root, config, *matrices, {panel: features}, cache, disease)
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
               limitation='Five-run panel selected using external information; external transfer is exploratory.',
               external_cohorts=sorted(emeta.series.unique().tolist())))
    if not render_plot:
        return settings
    with plt.rc_context(publication.STYLE):
        if disease == 'BC':
            fig = candidate_comparison.bc_external_confusion_figure(predictions, len(features))
        else:
            fig = candidate_comparison.cohort_confusion_figure(
                predictions, disease, f'{disease_name(disease)}: original and external classification with {len(features)} prioritised CpGs')
        publication.save_publication(fig, group, 'candidate_cohort_confusion_matrices')
    return settings


def genomic_context(source, group, expected, disease='BC'):
    from post_evaluation_support.expression_publication import inputs, context
    annotation, effects, _ = inputs(source, disease, count=len(expected))
    if set(annotation.index) != set(expected) or not effects.index.equals(annotation.index):
        raise ValueError(f'Genomic context does not match the selected {disease} panel')
    (group/'data').mkdir(parents=True, exist_ok=True)
    (group/'plots').mkdir(exist_ok=True)
    annotation.to_csv(group/'data/annotation.tsv', sep='\t')
    effects[['methylation_delta_beta']].to_csv(group/'data/effects.tsv', sep='\t')
    context(annotation, effects, group, disease_name(disease), panel_label='prioritised')
    from post_evaluation_support.candidate_tables import run as export_candidates
    for name in ('fixed_candidate_panel.tsv', 'candidate_genomic_annotation.tsv'):
        shutil.copyfile(source/'data'/name, group/'data'/name)
    export_candidates(group, disease)


def group_folder(output, name):
    """Create the data and plot directories directly under generated/name."""
    group = output / name
    for part in ('data', 'plots'):
        (group / part).mkdir(parents=True, exist_ok=True)
    print(f'{name} data: {group / "data"}')
    print(f'{name} plots: {group / "plots"}')
    return group


def consensus(output, dataset, runs, disease='BC'):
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
    threshold = analysis.panel_threshold(disease)
    panel = pd.read_csv(group/'data'/f'likely_positive_within_criterion_abs_external_ge_{threshold:.2f}_{suffix}.tsv',
                        sep='\t')
    validate_panel(panel, threshold)
    verified, _, internal, external = analysis.load_panel(dataset, disease, None)
    if set(verified.CpG_ID) != set(panel.CpG_ID):
        raise ValueError('Candidate export differs from the five-run selection')
    for key, column in [('Internal_delta_beta', internal), ('External_delta_beta', external),
                        ('External_p_value','External_p_value'), ('External_FDR','External_FDR')]:
        np.testing.assert_allclose(panel[key], panel.CpG_ID.map(verified.set_index('CpG_ID')[column]),
                                   rtol=1e-10, atol=0)
    print(f"Consensus: {overlap['common_to_all_runs']} CpGs in all five runs, "
          f"{len(panel)} pass the external criterion")
    return panel


def validate_panel(panel, threshold=.30):
    keep = (panel.n_runs.eq(5) & panel.External_delta_beta.abs().ge(threshold)
            & panel.External_p_value.lt(.01) & panel.External_FDR.lt(.01)
            & (panel.External_delta_beta * panel.Internal_delta_beta).gt(0))
    if panel.empty or panel.CpG_ID.duplicated().any() or not keep.all():
        raise ValueError('Invalid five-run external criterion table')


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
