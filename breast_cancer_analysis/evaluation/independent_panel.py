"""Recompute GSE52865 predictions with the five-run candidate features."""
import json
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from post_evaluation_support import classifiers, foundations, independent_feature_verification as geo
from post_evaluation_support.analysis import RANDOM_SEED
from post_evaluation_support.expression_resources import download
from evaluation.plot_GSE52865_parts_C_D import render_independent


def compare(group, cache, features, settings, offline):
    work = cache/'independent'
    for name in ('data', 'models', 'cross_validation'):
        (work/name).mkdir(parents=True, exist_ok=True)
    download(geo.URL, work/'source/GSE52865_series_matrix.txt.gz', offline)
    plan = {'panels': {'candidates_only': features}}
    x, meta, audit = geo.prepare(cache, work, plan)
    transfer, models = geo.predict(cache, work, plan, x)
    transfer = transfer.join(meta[['series', 'label', 'group']], on='sample_id', validate='many_to_one')
    transfer.to_csv(work/'patient_predictions.tsv', sep='\t', index=False)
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
