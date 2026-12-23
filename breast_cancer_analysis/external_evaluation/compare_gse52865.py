"""Use GSE52865 as a separate external prioritisation cohort for the BC five-run panel."""
import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from compare_gse69914 import GROUPS, ROOT, export_comparison
from geo_common import read_header
from replication_metrics import EXTERNAL, INTERNAL, external_inference

ACCESSION = 'GSE52865'


def ranked_cpgs(dataset):
    generated = dataset/'generated'
    group = generated/'consensus_delta_beta/data'
    source = pd.read_table(group/'test_seeds_pna_external_support_composite_GSE69914_cpgs.tsv')
    niapu = pd.read_csv(dataset/'preprocessed/out_gene_rankings_bc_test.csv',sep=r'\s+',
                        header=None,names=['node','score','label'])
    niapu['CpG_ID'] = niapu.node.str.split('_',n=1).str[0]
    niapu_score = niapu.loc[niapu.label.eq(2)].groupby('CpG_ID').score.max()
    suffix = 'PNA_'+dataset.name.removeprefix('data_')
    run_scores = []
    for i in range(1,6):
        table = pd.read_table(generated/'evaluation'/f'run{i}'/f'likely_positive_all_predictions_{suffix}.tsv',
                              usecols=['CpG_ID','prediction_group','pred_labels','pred_probs'])
        rows = table.loc[table.prediction_group.eq('likely_positive') & table.pred_labels.eq(2)]
        run_scores.append(rows.groupby('CpG_ID').pred_probs.max().rename(f'run{i}'))
    pna_score = pd.concat(run_scores,axis=1,join='inner').mean(axis=1)
    groups = []
    for name in GROUPS:
        frame = source.loc[source.group.eq(name),['group','CpG_ID',INTERNAL]].copy()
        if name == 'Seeds':
            frame['ranking_score'] = frame[INTERNAL].abs()
            frame['ranking_method'] = 'Absolute GSE66695 delta beta'
        else:
            scores = niapu_score if name == 'NIAPU alone' else pna_score
            if set(scores.index) != set(frame.CpG_ID):
                raise ValueError(f'{name}: rankings disagree with the original five-run comparison')
            frame['ranking_score'] = frame.CpG_ID.map(scores)
            frame['ranking_method'] = 'Maximum NIAPU class-2 node score' if name == 'NIAPU alone' else (
                'Mean of the highest class-2 prediction probabilities per run')
        frame = frame.sort_values(['ranking_score','CpG_ID'],ascending=[False,True]).reset_index(drop=True)
        frame['k'] = frame.index+1
        groups.append(frame)
    ranked = pd.concat(groups,ignore_index=True)
    if ranked.duplicated(['group','CpG_ID']).any() or ranked[[INTERNAL,'ranking_score']].isna().any().any():
        raise ValueError('Missing or duplicated discovery effects or ranking scores')
    return ranked


def cohort(path, wanted):
    summaries, matched = [], []
    with gzip.open(path,'rt') as source:
        samples, header = read_header(source)
        labels = pd.Series(header['!Sample_source_name_ch1'][0]).map(
            {'Breast tumour':1,'Normal breast tissue':0})
        if labels.value_counts().to_dict() != {0:17,1:40} or header['!Sample_platform_id'] != [['GPL13534']*57]:
            raise ValueError('Unexpected GSE52865 cohort classes or platform')
        metadata = pd.DataFrame({'sample_id':samples,'series':ACCESSION,'label':labels.astype(int),
                                 'group':labels.map({0:'Morphologically normal breast',1:'Breast cancer'}),
                                 'included':True})
        for chunk in pd.read_csv(source,sep='\t',header=None,names=['CpG_ID',*samples],
                                 comment='!',chunksize=10000,index_col='CpG_ID'):
            chunk = chunk.loc[chunk.index.str.fullmatch(r'cg\d+')]
            if not len(chunk):
                continue
            values = chunk.to_numpy(dtype=float)
            if np.isinf(values).any() or np.nanmin(values)<0 or np.nanmax(values)>1:
                raise ValueError('Invalid GSE52865 beta value')
            summary = pd.DataFrame(index=chunk.index)
            for label,prefix in [(0,'Healthy'),(1,'BC')]:
                group = chunk.loc[:,labels.eq(label).to_numpy()]
                name = f'{prefix}_{ACCESSION}'
                summary[f'{name}_mean_beta'] = group.mean(axis=1)
                summary[f'{name}_SD'] = group.std(axis=1)
                summary[f'{name}_n'] = group.count(axis=1)
            summaries.append(summary)
            matched.append(chunk.loc[chunk.index.isin(wanted)])
        source.read()
    stats = pd.concat(summaries,verify_integrity=True).reset_index()
    stats[EXTERNAL] = stats[f'BC_{ACCESSION}_mean_beta']-stats[f'Healthy_{ACCESSION}_mean_beta']
    return metadata,external_inference(stats),pd.concat(matched,verify_integrity=True).T


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=ROOT/'data_corr_0.33_knn_n_3000_n_neg_10000')
    parser.add_argument('--matrix',type=Path)
    args = parser.parse_args()
    generated = args.folder/'generated'
    path = args.matrix or generated/'.accumulate_cache/independent/source/GSE52865_series_matrix.txt.gz'
    ranked = ranked_cpgs(args.folder)
    metadata, stats, beta = cohort(path,set(ranked.CpG_ID))
    print(f'{len(stats):,} CpGs in the FDR universe; {stats.External_testable.sum():,} testable',flush=True)
    export_comparison(generated/'consensus_delta_beta',ranked,metadata,stats,beta,ACCESSION)
