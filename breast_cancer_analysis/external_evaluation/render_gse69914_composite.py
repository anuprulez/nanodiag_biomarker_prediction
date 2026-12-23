"""Render the Seeds, NIAPU and PNA external support composites from five BC runs."""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

if __package__:
    from .compare_gse69914 import ACCESSION, GROUPS, ROOT, plot_composite
else:
    from compare_gse69914 import ACCESSION, GROUPS, ROOT, plot_composite
from compare_predictions import internal_statistics
from replication_metrics import PRIMARY_COHORT, EXTERNAL, INTERNAL, annotate_candidates, external_inference

sys.path.insert(0,str(ROOT))
from pipeline_support.dataset_configs import downstream_configs
from post_evaluation_support import panel_threshold


COHORTS = (PRIMARY_COHORT, 'GSE69914', 'GSE52865', 'GSE60185', 'GSE66313')


def load_reference(dataset, accession, offline):
    reference = ROOT/'external_evaluation/results'/accession/'shared_cpg_statistics.tsv'
    if reference.is_file():
        return external_inference(pd.read_table(reference))
    generated = dataset/'generated'
    cache = generated/'consensus_delta_beta/data'/f'external_cpg_statistics_{accession}.tsv.gz'
    if cache.is_file():
        return external_inference(pd.read_table(cache))
    path = ROOT/'external_evaluation/raw'/f'{accession}_series_matrix.txt.gz'
    if accession == 'GSE52865':
        from compare_gse52865 import cohort
        from post_evaluation_support.expression_resources import download
        from post_evaluation_support.independent_feature_verification import URL
        if not path.is_file():
            path = generated/'.accumulate_cache/independent/source'/path.name
            download(URL, path, offline)
    elif accession == 'GSE60185':
        from compare_gse60185 import cohort, contrast, CONTRASTS
    elif accession == 'GSE66313':
        from compare_gse66313 import cohort
    elif accession == 'GSE69914':
        from compare_gse69914 import cohort
    else:
        raise FileNotFoundError(reference)
    _, stats, _ = cohort(path, set())
    if accession == 'GSE60185':
        stats = contrast(stats, *next(iter(CONTRASTS.values())))
    temporary = cache.with_suffix('.part.gz')
    stats.to_csv(temporary, sep='\t', index=False)
    temporary.replace(cache)
    return stats


def render(config, accessions=(PRIMARY_COHORT,), thresholds=(panel_threshold('BC'),), offline=False):
    dataset = Path(config.p_base)
    group = dataset/'generated/consensus_delta_beta'
    source = pd.read_table(group/'data/delta_beta_stringent_seeds_and_pna_lp_five_runs.tsv')
    rankings = pd.read_csv(dataset/'preprocessed/out_gene_rankings_bc_test.csv', sep=r'\s+',
                           header=None, names=['test_gene_names','score','label'])
    manifest = pd.read_csv(config.p_split_manifest)
    if set(rankings.test_gene_names) != set(manifest.loc[manifest.split.eq('test'),'feature_name']):
        raise ValueError('NIAPU rankings do not match the test split')
    positive = rankings.loc[rankings.label.eq(2),['test_gene_names']]
    niapu = internal_statistics([positive],config.p_combined_pos_neg_signals,config.p_arrays)
    for accession in accessions:
        print(f'Five-run intersection support for {accession}', flush=True)
        reference = load_reference(dataset, accession, offline)
        result = render_thresholds(group, source, niapu, reference, accession, thresholds)
    return result


def render_thresholds(group, source, niapu, reference, accession, thresholds):
    fields = ['CpG_ID',EXTERNAL,'External_p_value','External_FDR','External_testable',
              f'Healthy_{accession}_n',f'BC_{accession}_n']
    for threshold in thresholds:
        tag = accession if accession == ACCESSION and thresholds == (.30,) else f'{accession}_intersection_ge_{threshold:.2f}'
        frames = []
        summary = []
        for name in GROUPS:
            if name == 'NIAPU alone':
                effects = niapu[['CpG_ID',INTERNAL]]
            else:
                flag = 'Seed' if name == 'Seeds' else 'PNA_LP_all_five_runs'
                effects = source.loc[source[flag],['CpG_ID','Original_delta_beta']].rename(
                    columns={'Original_delta_beta':INTERNAL})
            frame = effects.merge(reference[fields], on='CpG_ID', how='left', validate='one_to_one')
            frame = annotate_candidates(frame, effect_threshold=threshold, p_value_threshold=.01, fdr_threshold=.01)
            frame['within_criterion'] = frame.Meets_exploratory_criterion & frame.External_testable.eq(True)
            frame['measured'] = frame[f'Healthy_{accession}_n'].gt(0) & frame[f'BC_{accession}_n'].gt(0)
            frame['group'] = name
            if accession == PRIMARY_COHORT and threshold == panel_threshold('BC') and name != 'NIAPU alone':
                expected = set(source.loc[source[flag]&source.Criteria_status.eq('Pass'),'CpG_ID'])
                if expected != set(frame.loc[frame.within_criterion,'CpG_ID']):
                    raise ValueError(f'{name}: {accession} support differs from the active five-run comparison')
            if name == 'PNA prioritised':
                baseline = set(pd.concat(frames).CpG_ID)
                frame['PNA_only'] = ~frame.CpG_ID.isin(baseline)
            summary.append(dict(group=name,total=len(frame),measured=int(frame.measured.sum()),
                                within_criterion=int(frame.within_criterion.sum())))
            frames.append(frame)
        counts = pd.DataFrame(summary).set_index('group')
        table = pd.concat(frames, ignore_index=True)
        sets = [set(frame.loc[frame.within_criterion, 'CpG_ID']) for frame in frames]
        stem=f'test_seeds_pna_external_support_composite_{tag}'
        table.to_csv(group/'data'/f'{stem}_cpgs.tsv',sep='\t',index=False)
        counts.to_csv(group/'data'/f'{stem}_counts.tsv',sep='\t')
        with plt.rc_context({'font.size':10, 'axes.titlesize':12, 'axes.labelsize':10,
                             'xtick.labelsize':9, 'ytick.labelsize':9, 'font.family':'DejaVu Sans','font.weight':'normal','pdf.fonttype':42,
                             'svg.fonttype':'none'}):
            plot_composite(table,frames,counts,sets,group/'plots', tag, threshold)
        print(counts.to_string(),flush=True)
    return group/'plots'/f'{stem}.pdf'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    args = parser.parse_args()
    config, = downstream_configs(args.folder.resolve()/'config.yaml')
    config.p_arrays = str(ROOT/'train_gnn'/config.p_arrays)
    print(render(config))
