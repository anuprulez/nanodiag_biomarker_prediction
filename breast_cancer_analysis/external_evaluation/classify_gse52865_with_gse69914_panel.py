"""Evaluate the frozen GSE69914-supported BC panel on independent GSE52865."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from classify_gse69914 import ROOT
sys.path.insert(0,str(ROOT))
from external_evaluation.independent_panel import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT/'data_corr_0.2_knn_n_3000_n_neg_10000')
    args = parser.parse_args()
    generated = args.folder.resolve()/'generated'
    panel = pd.read_table(generated/'external_delta_beta/data/selected_cpgs_GSE69914.tsv')
    features = panel.CpG_ID.tolist()
    methods = json.loads((generated/'external_classification/data/methods_GSE69914.json').read_text())
    if len(set(features)) != 26 or features != methods['features'] or not panel.within_criterion.all():
        raise ValueError('The selected panel does not match the 26-CpG GSE66695-trained classifiers')

    caches = generated/'.accumulate_cache'
    cache = caches/'classification_GSE69914'
    source = cache/'independent/source/GSE52865_series_matrix.txt.gz'
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        existing = caches/'independent/source'/source.name
        source.symlink_to(existing.resolve())

    target = generated/'independent_classification_gse52865'
    target.mkdir(exist_ok=True)
    suffix = '_GSE69914_panel_GSE52865'
    with tempfile.TemporaryDirectory(dir=target) as staging:
        staging = Path(staging)/'independent_classification_gse52865'
        staging.mkdir()
        compare(staging, cache, features, methods['foundation_settings'], offline=True)
        predictions = pd.read_table(staging/'data/predictions.tsv')
        metrics = pd.read_table(staging/'data/performance.tsv')
        aucs = []
        for (cohort, model), rows in predictions.groupby(['cohort','model']):
            assert len(rows)==57 and rows.sample_id.is_unique
            assert rows.label.value_counts().to_dict()=={1:40,0:17}
            aucs.append(dict(cohort=cohort, model=model,
                             AUROC=roc_auc_score(rows.label, rows.probability),
                             average_precision=average_precision_score(rows.label, rows.probability)))
        assert len(aucs)==8
        report = metrics.merge(pd.DataFrame(aucs),on=['cohort','model'],validate='one_to_one')
        report.to_csv(staging/'data/performance.tsv',sep='\t',index=False)
        path = staging/'data/methods.json'
        audit = json.loads(path.read_text())
        audit.update(panel_selection_cohort='GSE69914', external_test_cohort='GSE52865',
                     frozen_model_training_cohort='GSE66695',
                     threshold=.5, panel_size=26)
        path.write_text(json.dumps(audit,indent=2)+'\n')
        for part in ('data','plots'):
            (target/part).mkdir(exist_ok=True)
            for artifact in (staging/part).iterdir():
                extensions = ''.join(artifact.suffixes)
                stem = artifact.name.removesuffix(extensions)
                shutil.copyfile(artifact,target/part/f'{stem}{suffix}{extensions}')
        cv_target = generated/'independent_external_cohort/plots'
        cv_target.mkdir(parents=True,exist_ok=True)
        for artifact in (staging.parent/'independent_external_cohort/plots').iterdir():
            shutil.copyfile(artifact,cv_target/f'{artifact.stem}{suffix}{artifact.suffix}')
        print(report[['cohort','model','AUROC','balanced_accuracy_at_0_5','accuracy_at_0_5',
                      'sensitivity_at_0_5','specificity_at_0_5']].to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
