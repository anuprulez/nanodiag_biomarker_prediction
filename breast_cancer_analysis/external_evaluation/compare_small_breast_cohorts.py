"""Audit the BC 0.33 five-run PNA union in GSE101443 and GSE78751."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
from scipy.stats import t
from scipy.stats import spearmanr

from compare_gse69914 import CRITERION, ROOT, save
from geo_common import digest, read_header
from replication_metrics import EXTERNAL, INTERNAL, annotate_candidates, bh_adjust, external_inference

ACCESSIONS = ('GSE101443', 'GSE78751')


def parse_metadata(samples, header, accession):
    assert header['!Sample_platform_id'] == [['GPL13534']*len(samples)]
    phenotype = {row[0].split(':',1)[0]: [item.split(':',1)[1].strip() for item in row]
                 for row in header['!Sample_characteristics_ch1']}
    if accession == 'GSE101443':
        tissue = pd.Series(phenotype['tumor status'])
        labels = tissue.map({'Primary tumor':1,'Adjacent normal':0})
        if labels.value_counts().to_dict()!={0:4,1:4} or labels.isna().any():
            raise ValueError('Expected four tumor and four adjacent-normal arrays')
        patient = phenotype['patient id']
    else:
        tissue = pd.Series(phenotype['tissue type'])
        if tissue.value_counts().to_dict()!={'IDC':23,'LN':12,'NAT':4}:
            raise ValueError('Expected 23 primary, 12 lymph-node, and 4 adjacent-normal arrays')
        labels = tissue.map({'IDC':1,'NAT':0})
        patient = ['']*len(samples)
    meta = pd.DataFrame(dict(sample_id=samples,series=accession,tissue=tissue,label=labels,
                             patient_id=patient,sample_title=header['!Sample_title'][0]))
    meta['included']=meta.label.notna()
    if accession=='GSE101443':
        pairs=meta.pivot(index='patient_id',columns='label',values='sample_id').sort_index()
        assert pairs.shape==(4,2) and pairs.notna().all().all()
    else:
        pairs=None
    return meta,pairs


def paired_stats(matrix, pairs):
    delta = matrix[pairs[1].tolist()].to_numpy()-matrix[pairs[0].tolist()].to_numpy()
    frame = pd.DataFrame(delta,index=matrix.index)
    count = frame.count(axis=1)
    mean = frame.mean(axis=1)
    se = frame.std(axis=1)/np.sqrt(count)
    valid = count.ge(2)&se.gt(0)&np.isfinite(se)
    p = pd.Series(np.nan,index=matrix.index)
    p.loc[valid] = 2*t.sf((mean[valid]/se[valid]).abs(),count[valid]-1)
    margin = pd.Series(t.ppf(.975,count-1)*se,index=matrix.index)
    return pd.DataFrame({'paired_n':count,'paired_delta':mean,'paired_P':p,
                         'paired_CI95_low':(mean-margin).where(valid),
                         'paired_CI95_high':(mean+margin).where(valid),
                         'paired_testable':valid})


def cohort(path, accession):
    chunks, paired = [], []
    with gzip.open(path,'rt') as source:
        samples,header=read_header(source)
        metadata,pairs=parse_metadata(samples,header,accession)
        for chunk in pd.read_csv(source,sep='\t',header=None,names=['CpG_ID',*samples],
                                 comment='!',chunksize=10000,index_col='CpG_ID',
                                 na_values=['null','NULL','n/a']):
            chunk=chunk.loc[chunk.index.str.fullmatch(r'cg\d+')]
            if not len(chunk):
                continue
            values=chunk.to_numpy(dtype=float)
            if np.isinf(values).any() or np.nanmin(values)<0 or np.nanmax(values)>1:
                raise ValueError('Invalid deposited beta value')
            stats=pd.DataFrame(index=chunk.index)
            for label,prefix in [(0,'Healthy'),(1,'BC')]:
                group=chunk.loc[:,metadata.label.eq(label).to_numpy()]
                key=f'{prefix}_{accession}'
                stats[f'{key}_mean_beta']=group.mean(axis=1)
                stats[f'{key}_SD']=group.std(axis=1)
                stats[f'{key}_n']=group.count(axis=1)
            chunks.append(stats)
            if pairs is not None:
                paired.append(paired_stats(chunk,pairs))
        source.read()
    stats=pd.concat(chunks,verify_integrity=True).reset_index()
    stats[EXTERNAL]=stats[f'BC_{accession}_mean_beta']-stats[f'Healthy_{accession}_mean_beta']
    stats=external_inference(stats)
    if paired:
        p=pd.concat(paired,verify_integrity=True).reset_index()
        p['paired_FDR']=bh_adjust(p.paired_P)
        stats=stats.merge(p,on='CpG_ID',validate='one_to_one')
        np.testing.assert_allclose(stats.loc[stats.paired_n.eq(4),EXTERNAL],
                                   stats.loc[stats.paired_n.eq(4),'paired_delta'],atol=1e-12,rtol=0)
        stats=stats.rename(columns={key:f'welch_{key}' for key in
            (EXTERNAL,'External_p_value','External_FDR','External_testable','External_CI95_low','External_CI95_high')})
        stats=stats.rename(columns={'paired_delta':EXTERNAL,'paired_P':'External_p_value',
            'paired_FDR':'External_FDR','paired_testable':'External_testable',
            'paired_CI95_low':'External_CI95_low','paired_CI95_high':'External_CI95_high'})
    return metadata,stats


def annotate(ranked,stats,accession):
    frame=annotate_candidates(ranked.merge(stats,on='CpG_ID',how='left',validate='one_to_one'),
                              effect_threshold=.30,p_value_threshold=.01,fdr_threshold=.01)
    frame['measured']=frame.paired_n.gt(0) if accession=='GSE101443' else (
        frame[f'Healthy_{accession}_n'].gt(0)&frame[f'BC_{accession}_n'].gt(0))
    frame['within_criterion']=frame.Meets_exploratory_criterion & frame.External_testable.eq(True)
    frame['new_within_criterion']=frame.within_criterion & frame.outside_seeds_and_NIAPU
    return frame


def effect_plot(frame, folder, accession, contrast):
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
    measured=frame.loc[frame.measured]
    for novel,color,label in [(False,'#245788','Also in seeds or NIAPU'),(True,'#934500','PNA only')]:
        group=measured.loc[measured.outside_seeds_and_NIAPU.eq(novel)]
        ax.scatter(group[INTERNAL],group[EXTERNAL],s=15,facecolor='none',edgecolor=color,
                   linewidth=.8,alpha=.64,label=label)
        passing=group.loc[group.within_criterion]
        ax.scatter(passing[INTERNAL],passing[EXTERNAL],s=26,color=color)
    ax.axline((0,0),slope=1,ls=':',lw=.8,color='#88939f')
    ax.axhline(0,color='#c8d0d8',lw=.8)
    ax.axvline(0,color='#c8d0d8',lw=.8)
    for y in (-.30,.30):
        ax.axhline(y,ls='--',lw=.8,color='#88939f')
    ax.set(xlabel='GSE66695 original Δβ',ylabel=f'{accession} external Δβ',
           title=f'{accession}: {contrast}')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,loc='best',fontsize=9)
    fig.supxlabel('Filled markers meet the external criterion',fontsize=9)
    save(fig,folder,'PNA_five_run_union_external_effects',accession)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=ROOT/'data_corr_0.33_knn_n_3000_n_neg_10000')
    args=parser.parse_args()
    dataset=args.folder.resolve()
    out=dataset/'generated/consensus_delta_beta'
    prior=pd.read_table(out/'data/PNA_five_run_union_external_cohort_cpgs.tsv')
    fixed=['CpG_ID',INTERNAL,'n_runs','runs','in_seeds','in_NIAPU','outside_seeds_and_NIAPU']
    ranked=prior[fixed].drop_duplicates()
    assert len(ranked)==ranked.CpG_ID.nunique()==456
    assert ranked.outside_seeds_and_NIAPU.sum()==129
    discovery=pd.read_table(OmegaConf.load(dataset/'config.yaml').p_sample_metadata)
    summaries=[]
    for accession in ACCESSIONS:
        path=ROOT/'external_evaluation/raw'/f'{accession}_series_matrix.txt.gz'
        meta,stats=cohort(path,accession)
        if set(discovery.geo_accession)&set(meta.sample_id):
            raise ValueError(f'{accession} shares a GSE66695 sample accession')
        paired=accession=='GSE101443'
        contrast='Basal-like tumor vs paired adjacent normal' if paired else 'Primary TNBC vs adjacent normal arrays'
        frame=annotate(ranked,stats,accession)
        frame['cohort']=accession
        frame['contrast']=contrast
        frame.to_csv(out/'data'/f'PNA_five_run_union_{accession}.tsv',sep='\t',index=False)
        stats.to_csv(out/'data'/f'external_cpg_statistics_{accession}.tsv.gz',sep='\t',index=False)
        meta.to_csv(out/'data'/f'external_samples_{accession}.tsv',sep='\t',index=False)
        measured=frame.loc[frame.measured]
        tested=frame.loc[frame.External_testable.eq(True)]
        summary=dict(cohort=accession,contrast=contrast,union_CpGs=len(frame),
                     measured=len(measured),testable=len(tested),passing=int(frame.within_criterion.sum()),
                     novel_passing=int(frame.new_within_criterion.sum()),
                     five_run_passing=int((frame.n_runs.eq(5)&frame.within_criterion).sum()),
                     PNA_only_measured=int((frame.measured&frame.outside_seeds_and_NIAPU).sum()),
                     FDR_universe=len(stats),test='paired t-test' if paired else 'Welch t-test',
                     spearman_r=spearmanr(measured[INTERNAL],measured[EXTERNAL]).statistic)
        if paired:
            fields={key:f'welch_{key}' for key in (EXTERNAL,'External_p_value','External_FDR','External_testable')}
            sensitivity=annotate_candidates(frame.drop(columns=list(fields)).rename(
                columns={value:key for key,value in fields.items()}),effect_threshold=.30,
                p_value_threshold=.01,fdr_threshold=.01)
            check=sensitivity.Meets_exploratory_criterion&sensitivity.External_testable.eq(True)
            frame['welch_within_criterion']=check
            frame.to_csv(out/'data'/f'PNA_five_run_union_{accession}.tsv',sep='\t',index=False)
            summary.update(welch_passing=int(check.sum()),
                           welch_novel_passing=int((check&sensitivity.outside_seeds_and_NIAPU).sum()))
        summaries.append(summary)
        audit=dict(source_sha256=digest(path),criterion=CRITERION,analysis=summary,
                   included_arrays=meta.loc[meta.included].label.astype(int).value_counts().to_dict(),
                   excluded_arrays=int((~meta.included).sum()),GSE66695_accession_overlap=[],
                   limitation=('Four biological pairs; parametric inference is sensitive to individual pairs.'
                               if paired else 'Four adjacent-normal arrays represent three pools and one single tissue; no donor-level unpooling.'))
        (out/'data'/f'external_audit_{accession}.json').write_text(json.dumps(audit,indent=2)+'\n')
        effect_plot(frame,out/'plots',accession,contrast)
        print(summary,flush=True)
        print(frame.loc[frame.new_within_criterion,['CpG_ID','n_runs',EXTERNAL,'External_FDR']].to_string(index=False),flush=True)
    table=pd.DataFrame(summaries)
    table.to_csv(out/'data'/ 'PNA_five_run_union_GSE101443_GSE78751_summary.tsv',sep='\t',index=False)


if __name__=='__main__':
    main()
