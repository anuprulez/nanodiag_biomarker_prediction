#!/usr/bin/env python3
"""Donor-grouped AML CV on GSE63409."""
from pathlib import Path
import csv,gzip,json,hashlib,gc,sys
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,roc_auc_score,average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
from post_evaluation_support.foundations import foundation_estimator
MODELS={'Random Forest':'random_forest','XGBoost':'xgboost','TabPFN3':'TabPFN3','TabICLv2':'TabICLv2'}
SEED=20261031

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prepare(original,out,plan,source):
    (out/'source').mkdir(exist_ok=True)
    wanted=set(plan['features']);meta={};rows={}
    with gzip.open(source,'rt') as handle:
        for line in handle:
            fields=next(csv.reader([line],delimiter='\t'))
            if not fields:continue
            if fields[0]=='!series_matrix_table_begin':
                samples=next(csv.reader([next(handle)],delimiter='\t'))[1:];break
            if fields[0].startswith('!Sample_'):meta.setdefault(fields[0],[]).append(fields[1:])
        assert samples==meta['!Sample_geo_accession'][0] and len(set(samples))==74
        assert meta['!Sample_platform_id']==[['GPL13534']*74]
        for fields in csv.reader(handle,delimiter='\t'):
            if not fields:continue
            if fields[0]=='!series_matrix_table_end':break
            if fields[0] in wanted:
                assert fields[0] not in rows
                rows[fields[0]]=pd.to_numeric(pd.Series(fields[1:]),errors='coerce').to_numpy(float)
        else:raise ValueError('Truncated matrix')
    plan['features'] = [c for c in plan['features'] if c in rows and np.isfinite(rows[c]).any()]
    wanted=set(plan['features'])
    if not wanted: raise ValueError('No measurable prioritised sites')
    x=pd.DataFrame(rows,index=pd.Index(samples,name='sample_id'))[plan['features']]
    if not (x.isna() | ((x>=0)&(x<=1))).all().all(): raise ValueError('Invalid beta')
    chars=meta['!Sample_characteristics_ch1']
    def field(prefix):
        found=[row for row in chars if all(v.startswith(prefix+': ') for v in row)]
        assert len(found)==1
        return [v.split(': ',1)[1] for v in found[0]]
    status=field('subject status');print('Subject status:',set(status),flush=True)
    assert set(status)=={'normal','AML'},set(status)
    annotations=pd.DataFrame(dict(sample_id=samples,series='GSE63409',donor=field('subject id'),
        label=[int(v=='AML') for v in status],status=status,title=meta['!Sample_title'][0],phenotype=field('phenotype'))).set_index('sample_id')
    donors=annotations.groupby('donor').label.agg(['first','nunique'])
    assert donors['nunique'].eq(1).all()
    assert len(donors)==20 and donors['first'].sum()==15
    previous_ids=set(original.index)
    a=original[plan['features']].to_numpy(float)
    duplicates=[sid for sid,row in x.iterrows() if np.any(np.all(np.isclose(a,row.to_numpy()[None,:],rtol=0,atol=1e-12,equal_nan=True),axis=1))]
    overlap=sorted(set(samples)&previous_ids)
    assert not overlap and not duplicates,(overlap,duplicates)
    for folder in ['data','cross_validation']:(out/folder).mkdir(exist_ok=True)
    x.to_csv(out/'data/independent_beta.tsv.gz',sep='\t',compression={'method':'gzip','mtime':0})
    annotations.to_csv(out/'data/sample_annotations.tsv',sep='\t')
    (out/'source/sample_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    audit=dict(n_specimens=74,AML_specimens=44,normal_specimens=30,AML_donors=15,normal_donors=5,n_features=len(wanted),
               missing_values=int(x.isna().sum().sum()),overlapping_accessions=overlap,duplicate_CpG_profiles=duplicates,
               source_sha256=digest(source),selection_history='Five-run GSE58477 PNA consensus excluding seeds, passing the GSE124413 primary screen, matched by probe availability')
    (out/'data/input_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return x,annotations

def evaluate(out, plan, x, meta):
    torch.set_num_threads(4)
    features=plan['features']
    plan_path=out/'frozen_analysis_plan.json'
    plan_path.write_text(json.dumps(plan,indent=2,default=str)+'\n')
    donors=meta.groupby('donor',sort=True).label.first()
    donor_folds={}
    for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(donors)),donors),1):
        for donor in donors.index[te]:donor_folds[donor]=fold
    meta['fold']=meta.donor.map(donor_folds)
    assert meta.groupby('donor').fold.nunique().eq(1).all()
    assert meta.groupby('fold').label.nunique().eq(2).all()
    meta.to_csv(out/'cross_validation/fold_assignments.tsv',sep='\t')
    cv=[]
    for name,suffix in MODELS.items():
        for fold in range(1,6):
            train=np.flatnonzero(meta.fold.to_numpy()!=fold);test=np.flatnonzero(meta.fold.to_numpy()==fold)
            assert not set(meta.donor.iloc[train])&set(meta.donor.iloc[test])
            path=out/f'cross_validation/{suffix}_fold{fold}.tsv'
            print('CV',name,fold,flush=True)
            params=plan['model_settings'][name].copy()
            if name in ['TabPFN3','TabICLv2']:
                params['device']='cuda' if torch.cuda.is_available() else 'cpu'
                model=foundation_estimator(name,{'parameters':params})
            else:model=make_pipeline(SimpleImputer(strategy='median'),(RandomForestClassifier if name=='Random Forest' else XGBClassifier)(**params))
            model.fit(x.iloc[train],meta.label.iloc[train].to_numpy())
            p=model.predict_proba(x.iloc[test])[:,1]
            d=pd.DataFrame(dict(sample_id=x.index[test],model=name,label=meta.label.iloc[test].to_numpy(),donor=meta.donor.iloc[test].to_numpy(),
                probability=p,predicted_label_at_0_5=(p>=.5).astype(int),cohort='GSE63409_donor_CV',fold=fold,panel='candidates_only',series='GSE63409'))
            d.to_csv(path,sep='\t',index=False)
            del model;gc.collect();torch.cuda.empty_cache()
            assert d.sample_id.tolist()==x.index[test].tolist()
            cv.append(d)
    cv=pd.concat(cv,ignore_index=True)
    cv.to_csv(out/'cross_validation/out_of_fold_predictions.tsv',sep='\t',index=False)
    metrics=[]
    cv.to_csv(out/'data/predictions.tsv',sep='\t',index=False)
    for (cohort,name),d in cv.groupby(['cohort','model'],sort=False):
        assert len(d)==74 and not d.sample_id.duplicated().any()
        assert np.isfinite(d.probability).all() and d.probability.between(0,1).all()
        assert np.array_equal(d.predicted_label_at_0_5,(d.probability>=.5).astype(int))
        tn,fp,fn,tp=confusion_matrix(d.label,d.predicted_label_at_0_5,labels=[0,1]).ravel()
        metrics.append(dict(cohort=cohort,model=name,n_features=len(features),n_specimens=len(d),n_donors=d.donor.nunique(),accuracy=accuracy_score(d.label,d.predicted_label_at_0_5),
            macro_F1=f1_score(d.label,d.predicted_label_at_0_5,average='macro'),AUROC=roc_auc_score(d.label,d.probability),AP=average_precision_score(d.label,d.probability),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp)))
    metrics=pd.DataFrame(metrics);metrics.to_csv(out/'data/classification_metrics.tsv',sep='\t',index=False)
    (out/'evaluation_manifest.json').write_text(json.dumps(dict(plan_sha256=digest(plan_path),versions={p:version(p) for p in ['torch','scikit-learn','xgboost','tabpfn','tabicl']},
        CV_seed=SEED,CV_unit='donor; 15 AML patients and 5 normal donors',threshold=.5,
        caveat='Sorted AML blast/stem cell fractions versus normal hematopoietic progenitor fractions; cell composition differs. Confusion matrices count 74 cell-fraction specimens, not 74 people. No outcomes used for feature or model selection.'),indent=2)+'\n')
    print(metrics.to_string(index=False),flush=True)
