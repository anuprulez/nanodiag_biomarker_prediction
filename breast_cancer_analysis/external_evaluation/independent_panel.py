"""Recompute GSE52865 predictions with the five-run candidate features."""
import json
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from post_evaluation_support import classifiers, foundations, independent_feature_verification as geo
from post_evaluation_support.analysis import RANDOM_SEED
from post_evaluation_support.candidate_comparison import render_independent_cv
from post_evaluation_support.expression_resources import download
from external_evaluation.plot_GSE52865_parts_C_D import render_independent


def frozen_predictions(cache, features, offline):
    work = cache/'independent'
    for name in ('data', 'models', 'cross_validation'):
        (work/name).mkdir(parents=True, exist_ok=True)
    download(geo.URL, work/'source/GSE52865_series_matrix.txt.gz', offline)
    plan = {'panels': {'candidates_only': features}}
    x, meta, audit = geo.prepare(cache, work, plan)
    transfer, models = geo.predict(cache, work, plan, x)
    transfer = transfer.join(meta[['series', 'label', 'group']], on='sample_id', validate='many_to_one')
    transfer.to_csv(work/'patient_predictions.tsv', sep='\t', index=False)
    return work, x, meta, audit, transfer, models


def compare_frozen(group, cache, features, offline):
    """Score only the original-trained models. No fitting on GSE52865."""
    from post_evaluation_support import candidate_comparison, publication
    work, _, meta, audit, predictions, models = frozen_predictions(cache, features, offline)
    data = group/'data'
    data.mkdir(parents=True, exist_ok=True)
    (group/'plots').mkdir(exist_ok=True)
    cohort = 'independent_GSE52865'
    predictions['cohort'] = cohort
    metrics = []
    for model in geo.MODELS:
        frame = predictions.loc[predictions.model.eq(model)]
        if (frame.sample_id.duplicated().any() or set(frame.sample_id) != set(meta.index)
                or not frame.probability.between(0, 1).all()
                or not np.array_equal(frame.predicted_label_at_0_5, frame.probability.ge(.5))):
            raise ValueError(f'Invalid independent predictions for {model}')
        metrics.append(dict(cohort=cohort, model=model, n_features=len(features), n_samples=len(frame),
                            **classifiers.classification_metrics(frame.label, frame.probability)))
    predictions.to_csv(data/'predictions.tsv', sep='\t', index=False)
    pd.DataFrame(metrics).to_csv(data/'performance.tsv', sep='\t', index=False)
    for name in ('independent_beta.tsv.gz', 'independent_sample_annotations.tsv',
                 'input_audit.json', 'frozen_feature_coverage.tsv'):
        shutil.copyfile(work/'data'/name, data/name)
    (data/'methods.json').write_text(json.dumps(dict(features=features, models=models,
        source_sha256=audit['source_sha256'], training='GSE66695', selection_support='TCGA-BRCA',
        evaluation='GSE52865', threshold=0.5, inference_only=True), indent=2))
    with publication.plt.rc_context(publication.STYLE):
        fig = candidate_comparison.cohort_confusion_figure(
            predictions, 'BC', f'Breast cancer: GSE52865 independent classification with {len(features)} prioritised CpGs',
            external_control_label='Normal', external_only=True, external_cohort=cohort)
        publication.save_publication(fig, group, 'GSE52865_independent_confusion_matrices')


def compare(group, cache, features, settings, offline):
    work, x, meta, audit, transfer, models = frozen_predictions(cache, features, offline)
    x = x[features]
    y = meta.loc[x.index, 'label'].to_numpy(int)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED).split(x, y))
    rows = []
    for name in geo.MODELS:
        print(f'GSE52865: {name}, five-fold CV, {len(features)} CpGs', flush=True)
        for fold, (train, test) in enumerate(folds, 1):
            if name in settings:
                model = foundations.foundation_estimator(name, settings[name])
                model.fit(x.iloc[train], y[train])
            else:
                model = classifiers.fit_patient_model(name, x.iloc[train], y[train])
            prob = np.asarray(model.predict_proba(x.iloc[test])[:, 1])
            rows.append(pd.DataFrame(dict(sample_id=x.index[test], model=name, fold=fold,
                label=y[test], probability=prob, predicted_label_at_0_5=(prob >= .5).astype(int),
                cohort='GSE52865_patient_CV', panel='candidates_only')))
            del model
    cv = pd.concat(rows, ignore_index=True)
    cv.to_csv(work/'cross_validation/out_of_fold_predictions.tsv', sep='\t', index=False)
    render_independent(group, work, len(features))
    render_independent_cv(group, 'GSE52865', 'Breast cancer', len(features))
    data = group/'data'
    for filename in ['independent_beta.tsv.gz','independent_sample_annotations.tsv','input_audit.json','frozen_feature_coverage.tsv']:
        shutil.copyfile(work/'data'/filename, data/filename)
    (data/'methods.json').write_text(json.dumps(dict(features=features, seed=RANDOM_SEED,
        source_sha256=audit['source_sha256'], models=models), indent=2))
    predictions = pd.read_csv(data/'predictions.tsv', sep='\t')
    metrics = [dict(cohort=cohort, model=model, n_features=len(features), n_samples=len(frame),
                    **classifiers.classification_metrics(frame.label, frame.probability))
               for (cohort,model),frame in predictions.groupby(['cohort','model'])]
    pd.DataFrame(metrics).to_csv(data/'performance.tsv', sep='\t', index=False)
