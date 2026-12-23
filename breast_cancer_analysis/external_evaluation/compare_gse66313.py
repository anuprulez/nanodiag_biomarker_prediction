"""Test fixed five-run BC rankings against DCIS and adjacent normal from GSE66313."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pandas as pd

from compare_gse69914 import CRITERION, GROUPS, ROOT, export_comparison
from geo_common import digest, read_header
from replication_metrics import EXTERNAL, INTERNAL, annotate_candidates, external_inference

ACCESSION='GSE66313'


def rankings(dataset):
    generated=dataset/'generated'
    group=generated/'consensus_delta_beta/data'
    from compare_predictions import internal_statistics
    from pipeline_support.dataset_configs import downstream_configs

    config, = downstream_configs(dataset/'config.yaml')
    manifest = pd.read_csv(config.p_split_manifest)
    test = manifest.loc[manifest.split.eq('test')]
    seed_ids = test.loc[test.source.eq('seed'), 'feature_name'].str.split('_').str[0].unique()
    seed = pd.read_table(ROOT/'train_gnn'/config.p_seeds).set_index('probeID').loc[seed_ids, ['deltaBeta']]
    seed = seed.rename_axis('CpG_ID').reset_index().rename(columns={'deltaBeta': INTERNAL})
    seed['group'] = 'Seeds'
    niapu=pd.read_csv(dataset/'preprocessed/out_gene_rankings_bc_test.csv',sep=r'\s+',
                      header=None,names=['node','score','label'])
    niapu['CpG_ID']=niapu.node.str.split('_',n=1).str[0]
    niapu_score=niapu.loc[niapu.label.eq(2)].groupby('CpG_ID').score.max()
    if set(niapu.node) != set(test.feature_name):
        raise ValueError('NIAPU rankings do not match test nodes')
    positive = niapu.loc[niapu.label.eq(2), ['node']].rename(columns={'node': 'test_gene_names'})
    effects_niapu = internal_statistics([positive], config.p_combined_pos_neg_signals, ROOT/'train_gnn'/config.p_arrays)
    suffix='PNA_'+dataset.name.removeprefix('data_')
    runs=[]
    for i in range(1,6):
        calls=pd.read_table(generated/'evaluation'/f'run{i}'/f'likely_positive_all_predictions_{suffix}.tsv',
                            usecols=['CpG_ID','prediction_group','pred_labels','pred_probs',INTERNAL])
        calls=calls.loc[calls.prediction_group.eq('likely_positive') & calls.pred_labels.eq(2)]
        if calls.groupby('CpG_ID')[INTERNAL].nunique().gt(1).any():
            raise ValueError(f'Original effects differ within run {i}')
        runs.append(calls.groupby('CpG_ID').agg(ranking_score=('pred_probs','max'),
                    **{INTERNAL:(INTERNAL,'first')}).assign(run=i))
    calls=pd.concat(runs)
    effects=calls.groupby(level=0)[INTERNAL]
    if (effects.max()-effects.min()).abs().gt(1e-8).any():
        raise ValueError('Original effects differ across runs')
    pna=calls.groupby(level=0).agg(ranking_score=('ranking_score','mean'),
                n_runs=('run','nunique'),**{INTERNAL:(INTERNAL,'mean')}).reset_index()
    membership=pd.read_csv(group/'PNA_likely_positive_cpg_membership.csv').set_index('cpg')
    if not pna.set_index('CpG_ID').n_runs.eq(membership.n_runs).all() or len(pna)!=len(membership):
        raise ValueError('PNA prediction union fails the membership audit')
    pna['group']='PNA prioritised'
    pna['ranking_method']='Mean maximum class-2 probability in runs calling the CpG likely positive'
    seed['ranking_score']=seed[INTERNAL].abs()
    seed['ranking_method']='Absolute GSE66695 delta beta'
    niapu = effects_niapu[['CpG_ID', INTERNAL]].copy()
    niapu['group'] = 'NIAPU alone'
    niapu['ranking_score']=niapu.CpG_ID.map(niapu_score)
    niapu['ranking_method']='Maximum NIAPU class-2 node score'
    combined=pd.concat([seed,niapu,pna],ignore_index=True)
    if combined[[INTERNAL,'ranking_score']].isna().any().any() or combined.duplicated(['group','CpG_ID']).any():
        raise ValueError('Missing or duplicated discovery effects or ranking scores')
    return combined


def cohort(path,wanted):
    chunks, matched=[],[]
    with gzip.open(path,'rt') as source:
        samples,header=read_header(source)
        labels=pd.Series(header['!Sample_source_name_ch1'][0]).map({'DCIS':1,'Adjacent-Normal':0})
        if labels.value_counts().to_dict()!={1:40,0:15} or header['!Sample_platform_id']!=[['GPL13534']*55]:
            raise ValueError('Unexpected GSE66313 tissue groups or platform')
        tissue,=[row for row in header['!Sample_characteristics_ch1'] if row[0].startswith('tissue:')]
        if [item.split(': ',1)[1] for item in tissue]!=header['!Sample_source_name_ch1'][0]:
            raise ValueError('GSE66313 tissue and source metadata disagree')
        metadata=pd.DataFrame({'sample_id':samples,'series':ACCESSION,'label':labels.astype(int),
                               'group':labels.map({0:'Adjacent normal',1:'DCIS'}),'included':True,
                               'sample_title':header['!Sample_title'][0]})
        for chunk in pd.read_csv(source,sep='\t',header=None,names=['CpG_ID',*samples],
                                 comment='!',chunksize=10000,index_col='CpG_ID'):
            chunk=chunk.loc[chunk.index.str.fullmatch(r'cg\d+')]
            if not len(chunk):
                continue
            values=chunk.to_numpy(dtype=float)
            if np.isinf(values).any() or np.nanmin(values)<0 or np.nanmax(values)>1:
                raise ValueError('Invalid GSE66313 beta values')
            stats=pd.DataFrame(index=chunk.index)
            for label,prefix in [(0,'Healthy'),(1,'BC')]:
                group=chunk.loc[:,labels.eq(label).to_numpy()]
                key=f'{prefix}_{ACCESSION}'
                stats[f'{key}_mean_beta']=group.mean(axis=1)
                stats[f'{key}_SD']=group.std(axis=1)
                stats[f'{key}_n']=group.count(axis=1)
            chunks.append(stats)
            matched.append(chunk.loc[chunk.index.isin(wanted)])
        source.read()
    stats=pd.concat(chunks,verify_integrity=True).reset_index()
    stats[EXTERNAL]=stats[f'BC_{ACCESSION}_mean_beta']-stats[f'Healthy_{ACCESSION}_mean_beta']
    return metadata,external_inference(stats),pd.concat(matched,verify_integrity=True).T


def compare(dataset, ranked, metadata, stats, beta):
    output=dataset/'generated/consensus_delta_beta'
    data=output/'data'
    data.mkdir(parents=True, exist_ok=True)
    seeds_niapu=set(ranked.loc[~ranked.group.eq('PNA prioritised'),'CpG_ID'])
    pna=ranked.loc[ranked.group.eq('PNA prioritised')].merge(stats,on='CpG_ID',how='left',validate='one_to_one')
    pna=annotate_candidates(pna,effect_threshold=.30,p_value_threshold=.01,fdr_threshold=.01)
    pna['measured']=pna[f'Healthy_{ACCESSION}_n'].gt(0) & pna[f'BC_{ACCESSION}_n'].gt(0)
    pna['within_criterion']=pna.Meets_exploratory_criterion & pna.External_testable.eq(True)
    pna['outside_seeds_and_niapu']=~pna.CpG_ID.isin(seeds_niapu)
    pna['novel_within_criterion']=pna.within_criterion & pna.outside_seeds_and_niapu
    pna.to_csv(data/f'PNA_five_run_union_{ACCESSION}.tsv',sep='\t',index=False)
    summary=[]
    for minimum in range(1,6):
        rows=pna.loc[pna.n_runs.ge(minimum)]
        summary.append(dict(minimum_runs=minimum,PNA_CpGs=len(rows),measured=int(rows.measured.sum()),
                            outside_seeds_and_NIAPU=int(rows.outside_seeds_and_niapu.sum()),
                            passing=int(rows.within_criterion.sum()),
                            passing_outside_seeds_and_NIAPU=int(rows.novel_within_criterion.sum())))
    summary=pd.DataFrame(summary)
    summary.to_csv(data/f'PNA_minimum_run_support_{ACCESSION}.tsv',sep='\t',index=False)
    print(dataset.name,'\n',summary.to_string(index=False),flush=True)
    print(pna.loc[pna.novel_within_criterion,['CpG_ID','n_runs',EXTERNAL,'External_FDR']].to_string(index=False),flush=True)
    plotted=ranked.sort_values(['group','ranking_score','CpG_ID'],ascending=[True,False,True])
    plotted['k']=plotted.groupby('group').cumcount()+1
    export_comparison(output,plotted,metadata,stats,beta,ACCESSION,lesion='DCIS',control_label='Adjacent normal')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix',type=Path,default=ROOT/'external_evaluation/raw/GSE66313_series_matrix.txt.gz')
    parser.add_argument('--folders',type=Path,nargs='+',default=[
        ROOT/f'data_corr_{corr}_knn_n_3000_n_neg_10000' for corr in ('0.2','0.33')])
    args=parser.parse_args()
    datasets={path.resolve():rankings(path) for path in args.folders}
    wanted=set().union(*(set(frame.CpG_ID) for frame in datasets.values()))
    meta,stats,beta=cohort(args.matrix,wanted)
    checksum=digest(args.matrix)
    for dataset,ranked in datasets.items():
        config=OmegaConf.load(dataset/'config.yaml')
        discovery=pd.read_table(ROOT/'train_gnn'/config.p_sample_metadata)
        if set(discovery.geo_accession)&set(meta.sample_id):
            raise ValueError('GSE66313 and GSE66695 share GEO sample accessions')
        compare(dataset,ranked,meta,stats,beta)
        audit=dict(accession=ACCESSION,source_sha256=checksum,n_DCIS=40,n_adjacent_normal=15,
                   testable_CpGs=int(stats.External_testable.sum()),FDR_universe=len(stats),
                   external_criterion=CRITERION,pna_selection="union",plot_minimum_PNA_runs=1,GSE66695_accession_overlap=[],
                   test='Unpaired two-sided Welch; published matched pairs have no public Series Matrix pair identifiers.')
        data=dataset/'generated/consensus_delta_beta/data'
        (data/f'external_audit_{ACCESSION}.json').write_text(json.dumps(audit,indent=2)+'\n')
