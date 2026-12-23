"""Compare the five-run PNA consensus with GSE60185 by lesion and normal tissue type."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from compare_gse69914 import CRITERION, ROOT, export_comparison, save
from compare_gse52865 import ranked_cpgs
from geo_common import digest, read_header
from replication_metrics import EXTERNAL, INTERNAL, annotate_candidates, external_inference

ACCESSION = 'GSE60185'
EXPECTED = {'invasive':186,'mixed DCIS-invasive':31,'DCIS':22,
            'needle biopsy':29,'mammoplastic reduction':17}
NORMALS = ('needle biopsy','mammoplastic reduction')
CONTRASTS = {
    'invasive_vs_all_normal': (('invasive',), NORMALS),
    'invasive_vs_needle_biopsy': (('invasive',), ('needle biopsy',)),
    'invasive_vs_mammoplastic_reduction': (('invasive',), ('mammoplastic reduction',)),
    'DCIS_vs_all_normal': (('DCIS',), NORMALS),
    'mixed_vs_all_normal': (('mixed DCIS-invasive',), NORMALS),
    'all_tumor_vs_all_normal': (('invasive','DCIS','mixed DCIS-invasive'), NORMALS),
}
LABELS = ['Invasive vs all normal','Invasive vs needle biopsy',
          'Invasive vs mammoplastic reduction','DCIS vs all normal',
          'Mixed lesions vs all normal','All tumors vs all normal']


def sample_metadata(samples, header):
    source = header['!Sample_source_name_ch1'][0]
    attributes = {row[0].split(':',1)[0]: [item.split(':',1)[1].strip() for item in row]
                  for row in header['!Sample_characteristics_ch1']}
    tissue = attributes['sample tissue']
    if Counter(tissue) != EXPECTED or header['!Sample_platform_id'] != [['GPL13534']*len(samples)]:
        raise ValueError('Unexpected GSE60185 tissue groups or platform')
    label = np.array([group not in NORMALS for group in tissue],dtype=int)
    if not all((name == 'breast cancer tissue') == y and (state == 'breast cancer') == y
               for name,state,y in zip(source,attributes['disease state'],label)):
        raise ValueError('GSE60185 source and disease labels disagree')
    return pd.DataFrame({'sample_id':samples,'series':ACCESSION,'group':tissue,'label':label,
                         'age':pd.to_numeric(pd.Series(attributes['age']),errors='coerce'),
                         'source_name':source,'sample_title':header['!Sample_title'][0]})


def cohort(path, wanted):
    chunks, matched = [], []
    with gzip.open(path,'rt') as source:
        samples, header = read_header(source)
        metadata = sample_metadata(samples,header)
        masks = {group:metadata.group.eq(group).to_numpy() for group in EXPECTED}
        for chunk in pd.read_csv(source,sep='\t',header=None,names=['CpG_ID',*samples],
                                 comment='!',chunksize=5000,index_col='CpG_ID'):
            chunk = chunk.loc[chunk.index.str.fullmatch(r'cg\d+')]
            if not len(chunk):
                continue
            values = chunk.to_numpy(dtype=float)
            if np.isinf(values).any() or np.nanmin(values)<0 or np.nanmax(values)>1:
                raise ValueError('Invalid GSE60185 beta value')
            moments = pd.DataFrame(index=chunk.index)
            for i, mask in enumerate(masks.values()):
                group = values[:,mask]
                moments[f'n{i}'] = np.isfinite(group).sum(axis=1)
                moments[f'sum{i}'] = np.nansum(group,axis=1)
                moments[f'sq{i}'] = np.nansum(group**2,axis=1)
            chunks.append(moments)
            matched.append(chunk.loc[chunk.index.isin(wanted)])
        source.read()
    return metadata,pd.concat(chunks,verify_integrity=True),pd.concat(matched,verify_integrity=True).T


def contrast(moments, case, control):
    stats = pd.DataFrame(index=moments.index)
    position = {group:i for i,group in enumerate(EXPECTED)}
    for label, groups in [('Healthy',control),('BC',case)]:
        indices = [position[group] for group in groups]
        n,total,square = [moments[[f'{column}{i}' for i in indices]].sum(axis=1)
                           for column in ('n','sum','sq')]
        prefix = f'{label}_{ACCESSION}'
        stats[f'{prefix}_n'] = n
        stats[f'{prefix}_mean_beta'] = total/n.where(n.gt(0))
        variance = (square-total**2/n.where(n.gt(0))).clip(lower=0)/(n-1).where(n.ge(2))
        stats[f'{prefix}_SD'] = np.sqrt(variance)
    stats[EXTERNAL] = stats[f'BC_{ACCESSION}_mean_beta']-stats[f'Healthy_{ACCESSION}_mean_beta']
    return external_inference(stats.reset_index())


def compare_panel(consensus, stats):
    result = annotate_candidates(consensus.merge(stats,on='CpG_ID',how='left',validate='one_to_one'),
                                 effect_threshold=.30,p_value_threshold=.01,fdr_threshold=.01)
    result['measured'] = result[f'Healthy_{ACCESSION}_n'].gt(0) & result[f'BC_{ACCESSION}_n'].gt(0)
    result['within_criterion'] = result.Meets_exploratory_criterion & result.External_testable.eq(True)
    return result


def plot_sensitivity(output, results, summary):
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    indices=np.arange(len(summary))
    a.barh(indices,summary.within_criterion,color='#245788')
    a.set_yticks(indices,LABELS)
    a.invert_yaxis()
    a.set(xlabel='Consensus CpGs meeting the criterion',title='A   Passing CpGs by contrast',
          xlim=(0,max(summary.within_criterion.max()+4,5)))
    for i, row in enumerate(summary.itertuples()):
        a.text(row.within_criterion+.25,i,f'{row.within_criterion}/{row.measured}',va='center',fontsize=9)
    b.scatter(summary.spearman_r,indices,color='#137469',s=30)
    b.set_yticks(indices,LABELS)
    b.invert_yaxis()
    b.set(xlabel='Spearman correlation with GSE66695 Δβ',title='B   Effect concordance',
          xlim=(0,1.02))
    for ax in (a,b):
        ax.grid(axis='x',alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'{ACCESSION}: five-run PNA consensus across breast tissue contrasts\n{CRITERION}',fontsize=12)
    save(fig,output,'PNA_consensus_contrast_sensitivity',ACCESSION)

    joined = pd.concat(results.values(),ignore_index=True)
    passing = set(joined.loc[joined.within_criterion,'CpG_ID'])
    if not passing:
        return
    effects = joined.pivot(index='CpG_ID',columns='contrast',values=EXTERNAL).loc[:,list(CONTRASTS)]
    passing_table = joined.pivot(index='CpG_ID',columns='contrast',values='within_criterion').loc[:,list(CONTRASTS)]
    order = effects.loc[sorted(passing)].iloc[:,0].sort_values().index
    fig,ax=plt.subplots(figsize=(10,max(5,.25*len(order)+2)),layout='constrained')
    limit=max(.3,np.nanmax(np.abs(effects.loc[order].to_numpy())))
    image=ax.imshow(effects.loc[order],aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
    for row,column in np.argwhere(passing_table.loc[order].to_numpy()):
        ax.scatter(column,row,s=15,color='white',edgecolor='#1e2933',linewidth=.65)
    ax.set_xticks(range(len(LABELS)),LABELS,rotation=35,ha='right')
    ax.set_yticks(range(len(order)),order,fontsize=8)
    ax.set_title(f'{ACCESSION}: external Δβ across tissue contrasts\nDots indicate CpGs meeting the external criterion')
    fig.colorbar(image,ax=ax,label='External Δβ')
    save(fig,output,'PNA_consensus_tissue_contrast_heatmap',ACCESSION)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=ROOT/'data_corr_0.33_knn_n_3000_n_neg_10000')
    parser.add_argument('--matrix',type=Path,default=ROOT/'external_evaluation/raw/GSE60185_series_matrix.txt.gz')
    args=parser.parse_args()
    dataset=args.folder.resolve()
    generated=dataset/'generated'
    output=generated/'consensus_delta_beta'
    ranked=ranked_cpgs(dataset)
    consensus=ranked.loc[ranked.group.eq('PNA prioritised')].copy()
    membership=pd.read_csv(output/'data/PNA_likely_positive_cpg_membership.csv')
    if set(consensus.CpG_ID)!=set(membership.loc[membership.n_runs.eq(5),'cpg']):
        raise ValueError('Candidate IDs do not match the five-run archive')
    metadata,moments,beta=cohort(args.matrix,set(ranked.CpG_ID))
    config_path=dataset/'config.yaml'
    from omegaconf import OmegaConf
    config=OmegaConf.load(config_path)
    discovery=pd.read_table(config.p_sample_metadata)
    corresponding=metadata.sample_id.isin(discovery.geo_accession)
    if corresponding.any():
        raise ValueError('GSE60185 contains GSE66695 sample accessions')
    audit={'accession':ACCESSION,'source_sha256':digest(args.matrix),
           'matrix_CpGs':len(moments),'sample_counts':EXPECTED,'GSE66695_accession_overlap':[],
           'primary_contrast':next(iter(CONTRASTS)),'contrasts':CONTRASTS,
           'FDR':'BH across all CpGs separately per contrast','criterion':CRITERION,
           'limitation':'Exploratory unadjusted tissue comparisons; GEO accession identity does not establish donor independence.'}
    metadata.to_csv(output/'data'/f'all_sample_metadata_{ACCESSION}.tsv',sep='\t',index=False)
    (output/'data'/f'external_audit_{ACCESSION}.json').write_text(json.dumps(audit,indent=2)+'\n')
    results,summary={},[]
    for name,(case,control) in CONTRASTS.items():
        stats=contrast(moments,case,control)
        table=compare_panel(consensus,stats)
        matched=table.loc[table.measured]
        table['contrast']=name
        results[name]=table
        summary.append(dict(contrast=name,n_cases=sum(EXPECTED[g] for g in case),
                            n_controls=sum(EXPECTED[g] for g in control),consensus=len(consensus),
                            measured=len(matched),testable=int(table.External_testable.eq(True).sum()),
                            direction_concordant=int((matched[INTERNAL]*matched[EXTERNAL]>0).sum()),
                            within_criterion=int(table.within_criterion.sum()),
                            pearson_r=pearsonr(matched[INTERNAL],matched[EXTERNAL]).statistic,
                            spearman_r=spearmanr(matched[INTERNAL],matched[EXTERNAL]).statistic))
        if name==next(iter(CONTRASTS)):
            primary=metadata.assign(included=metadata.group.isin((*case,*control)))
            export_comparison(output,ranked,primary,stats,beta,ACCESSION)
    summary=pd.DataFrame(summary)
    summary.to_csv(output/'data'/f'PNA_consensus_contrast_summary_{ACCESSION}.tsv',sep='\t',index=False)
    pd.concat(results.values(),ignore_index=True).to_csv(
        output/'data'/f'PNA_consensus_contrasts_{ACCESSION}.tsv',sep='\t',index=False)
    plot_sensitivity(output/'plots',results,summary)
    print(summary.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
