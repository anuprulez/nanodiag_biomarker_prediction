"""Exploratory patient classification with a BC panel selected using an external cohort."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
from scipy.stats import t
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_gse69914 import ACCESSION, ROOT

from post_evaluation_support import analysis, candidate_comparison, classifiers, publication
from post_evaluation_support.selected_candidates import classify

EXTERNAL = 'external_transfer_selected_cohort'


def discrimination(predictions, accession, count, limitation):
    fig, (roc, pr) = plt.subplots(1,2,figsize=(11,5.6),layout='constrained')
    for ax in (roc,pr):
        ax.set(xlim=(0,1.02),ylim=(0,1.02),aspect='equal')
        ax.grid(alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    roc.plot([0,1],[0,1],':',color='#777777',label='Chance')
    pr.axhline(predictions.label.mean(),ls=':',color='#777777',label='Cancer prevalence')
    for name in classifiers.plotted_models(predictions):
        rows=predictions.loc[predictions.model.eq(name)]
        y,p=rows.label,rows.probability
        color=classifiers.COLORS[name]
        fpr,tpr,_=roc_curve(y,p)
        precision,recall,_=precision_recall_curve(y,p)
        roc.plot(fpr,tpr,color=color,lw=2,label=f'{name}  {roc_auc_score(y,p):.3f}')
        pr.step(recall,precision,where='post',color=color,lw=2,label=f'{name}  {average_precision_score(y,p):.3f}')
    roc.set(xlabel='1 − specificity',ylabel='Sensitivity',title='A   ROC · AUROC')
    pr.set(xlabel='Recall',ylabel='Precision',title='B   Precision–recall · AP')
    roc.legend(loc='lower right',fontsize=9)
    pr.legend(loc='lower left',fontsize=9)
    fig.suptitle(f'{accession} external classification · {count} PNA-prioritised CpGs\n{limitation}',fontsize=13)
    return fig


def panel_plots(original, ometa, external, emeta, panel, group, accession):
    stem=f'candidate_methylation_effects_{accession}'
    for name, matrix, meta, effect in [
        ('Original',original,ometa,'Internal_delta_beta'),
        ('External',external,emeta,'External_delta_beta'),
    ]:
        tumor,normal=matrix.loc[meta.label.eq(1)],matrix.loc[meta.label.eq(0)]
        a,b=tumor.var()/tumor.count(),normal.var()/normal.count()
        df=(a+b)**2/(a*a/(tumor.count()-1)+b*b/(normal.count()-1))
        delta=tumor.mean()-normal.mean()
        margin=t.ppf(.975,df)*np.sqrt(a+b)
        panel[f'{name}_patient_delta']=panel.CpG_ID.map(delta)
        panel[f'{name}_CI95_low']=panel.CpG_ID.map(delta-margin)
        panel[f'{name}_CI95_high']=panel.CpG_ID.map(delta+margin)
        np.testing.assert_allclose(panel[f'{name}_patient_delta'],panel[effect],atol=2e-9,rtol=0)
    panel.to_csv(group/'data'/f'{stem}.tsv',sep='\t',index=False)
    fig=publication.forest_figure(panel,'BC')
    fig.suptitle(f'{accession} · original and external methylation effects',fontsize=19,y=.985)
    publication.save_publication(fig,group,stem)

    order=emeta.sort_values('label',kind='stable').index
    n_normal=int(emeta.label.eq(0).sum())
    fig,ax=plt.subplots(figsize=(10.5,6.6),layout='constrained')
    image=ax.imshow(external.loc[order,panel.CpG_ID].T,aspect='auto',cmap='viridis',
                    vmin=0,vmax=1,interpolation='nearest',rasterized=True)
    ax.axvline(n_normal-.5,color='white',lw=1.5)
    ax.set_xticks([(n_normal-1)/2,(n_normal+len(order)-1)/2],
                  [f'Normal breast tissue (n={n_normal})',f'Breast cancer (n={len(order)-n_normal})'])
    ax.set_yticks(range(len(panel)),panel.CpG_ID,fontsize=8)
    ax.set_title(f'{accession} · {len(panel)} prioritised CpGs across patients')
    fig.colorbar(image,ax=ax,label='Methylation β')
    publication.save_publication(fig,group,f'external_patient_heatmap_{accession}')

    projection=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),PCA(n_components=2))
    projection.fit(original)
    points=pd.DataFrame(projection.transform(external),index=external.index,columns=['PC1','PC2']).join(emeta.label)
    points.to_csv(group/'data'/f'external_candidate_pca_{accession}.tsv',sep='\t')
    fig,ax=plt.subplots(figsize=(7,5.6),layout='constrained')
    for label,name,color in [(0,'Normal breast tissue','#0072B2'),(1,'Breast cancer','#D55E00')]:
        rows=points.loc[points.label.eq(label)]
        ax.scatter(rows.PC1,rows.PC2,alpha=.64,s=18,color=color,label=f'{name} (n={len(rows)})')
    pc1,pc2=projection[-1].explained_variance_ratio_
    ax.set(title=f'{accession} · projection onto GSE66695 principal components',
           xlabel=f'PC1 ({pc1:.1%} of GSE66695 variance)',ylabel=f'PC2 ({pc2:.1%} of GSE66695 variance)')
    ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
    publication.save_publication(fig,group,f'external_candidate_pca_{accession}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=ROOT/'data_corr_0.2_knn_n_3000_n_neg_10000')
    parser.add_argument('--external-accession',choices=('TCGA-BRCA','GSE69914','GSE52865'),default='TCGA-BRCA')
    args=parser.parse_args()
    accession=args.external_accession
    limitation=f'Exploratory transfer: {accession} labels informed CpG panel selection.'
    expected={'TCGA-BRCA':{1:785,0:98},'GSE69914':{1:305,0:50},'GSE52865':{1:40,0:17}}[accession]
    base=args.folder.resolve()
    config=OmegaConf.load(base/'config.yaml')
    for key in ('p_arrays', 'p_sample_metadata', 'tabpfn_model_path', 'tabicl_model_path'):
        if config.get(key):
            config[key] = str((ROOT/'train_gnn'/config[key]).resolve())
    external_group=base/'generated/external_delta_beta'
    source=external_group/'data'
    panel=pd.read_table(source/f'selected_cpgs_{accession}.tsv')
    features=panel.CpG_ID.tolist()
    count=len(features)
    if not features or len(set(features))!=count or not panel.within_criterion.all():
        raise ValueError(f'Expected distinct PNA CpGs that met the {accession} criterion')
    external=pd.read_table(source/f'external_beta_{accession}.tsv.gz',index_col=0)[features]
    emeta=pd.read_table(source/f'external_samples_{accession}.tsv',index_col='sample_id').loc[external.index]
    original=analysis.read_original(config.p_arrays,set(features))[features]
    ometa=analysis.original_metadata(config,original)
    if ometa.label.value_counts().to_dict()!={1:80,0:40} or emeta.label.value_counts().to_dict()!=expected:
        raise ValueError(f'Unexpected GSE66695 or {accession} class counts')
    if set(ometa.geo_accession)&set(emeta.index):
        raise ValueError('Overlapping GEO sample accessions')
    for frame in (original,external):
        if not frame.index.is_unique or np.isinf(frame.to_numpy()).any() or frame.isna().all().any():
            raise ValueError('Expected unique patients with complete panel beta values')

    group=base/'generated/external_classification'
    for subdir in ('plots','data'):
        (group/subdir).mkdir(parents=True,exist_ok=True)
    cache=base/'generated/.accumulate_cache'/f'classification_{accession}'
    (cache/'cache').mkdir(parents=True,exist_ok=True)
    original.to_pickle(cache/'cache/original.pkl')
    external.to_pickle(cache/'cache/external.pkl')
    with tempfile.TemporaryDirectory(dir=group) as temporary:
        temp=Path(temporary)
        for subdir in ('plots','data'):
            (temp/subdir).mkdir()
        settings=classify(temp,config,cache,(original,ometa,external,emeta),features,root=ROOT,disease='BC')
        predictions=pd.read_table(temp/'data/candidate_cohort_predictions.tsv')
        metrics=pd.read_table(temp/'data/candidate_cohort_performance.tsv')
        aucs=[]
        for (model,cohort),rows in predictions.groupby(['model','cohort']):
            aucs.append(dict(model=model,cohort=cohort,AUROC=roc_auc_score(rows.label,rows.probability),
                             average_precision=average_precision_score(rows.label,rows.probability)))
        metrics=metrics.merge(pd.DataFrame(aucs),on=['model','cohort'],validate='one_to_one')
        metrics.to_csv(group/'data'/f'candidate_cohort_performance_{accession}.tsv',sep='\t',index=False)
        shutil.copyfile(temp/'data/candidate_cohort_predictions.tsv',
                        group/'data'/f'candidate_cohort_predictions_{accession}.tsv')
        observed=predictions.loc[predictions.cohort.eq(EXTERNAL)]
        assert observed.groupby('model').size().eq(len(emeta)).all() and observed.model.nunique()==4
        fig=candidate_comparison.cohort_confusion_figure(
            predictions,'BC',f'{accession} · {count} PNA-prioritised CpGs',
            external_control_label='Normal breast' if accession in ('GSE52865','TCGA-BRCA') else 'Healthy')
        fig.text(.5,.025,limitation,ha='center',fontsize=12)
        publication.save_publication(fig,group,f'candidate_cohort_confusion_matrices_{accession}')
        publication.save_publication(discrimination(observed,accession,count,limitation),group,f'external_ROC_PR_{accession}')
    report=dict(discovery_cohort='GSE66695',external_cohort=accession,features=features,
                external_counts={'normal':expected[0],'breast_cancer':expected[1]},threshold=.5,
                preprocessing='Median imputation fitted on discovery cohort or within each discovery fold',
                trial_design='Five-fold discovery CV and full-discovery fit for external prediction',
                foundation_settings=settings,limitation=limitation)
    (group/'data'/f'methods_{accession}.json').write_text(json.dumps(report,indent=2)+'\n')
    panel_plots(original,ometa,external,emeta,panel,external_group,accession)
    print(metrics.loc[metrics.cohort.eq(EXTERNAL),['model','AUROC','average_precision',
          'accuracy_at_0_5','balanced_accuracy_at_0_5','sensitivity_at_0_5','specificity_at_0_5']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
