"""BC 0.33 five-run LP comparison with UCSC Xena TCGA.BRCA.sampleMap/HumanMethylation450.gz."""

from pathlib import Path
from build_tcga_reference import REFERENCE, PRIMARY_COHORT, main as build_reference
from compare_gse66313 import rankings
from compare_gse69914 import ROOT, export_comparison
from post_evaluation_support import analysis, panel_threshold
import pandas as pd
from replication_metrics import INTERNAL, EXTERNAL, annotate_candidates, external_inference

DEFAULT_FOLDER = Path(__file__).resolve().parents[1] / 'data_corr_0.33_knn_n_3000_n_neg_10000'


def compare(folder):
    data = folder / 'generated/consensus_delta_beta/data'
    ranked = rankings(folder)
    reference = REFERENCE / 'shared_cpg_statistics.tsv'
    if not reference.exists():
        build_reference()
    stats = external_inference(pd.read_table(reference))
    intersection = ranked.loc[ranked.group.ne('PNA prioritised') | ranked.n_runs.eq(5)]
    intersection = intersection.sort_values(['group', 'ranking_score', 'CpG_ID'],
                                            ascending=[True, False, True])
    intersection['k'] = intersection.groupby('group').cumcount() + 1
    beta, meta = analysis.read_external(ROOT, 'BC', set(intersection.CpG_ID))
    meta['included'] = True
    meta['group'] = meta.label.map({0: 'Solid tissue normal', 1: 'Primary tumor'})
    export_comparison(data.parent, intersection, meta.reset_index(), stats, beta,
                      PRIMARY_COHORT, control_label='Normal', effect_threshold=panel_threshold('BC'))
    stats = stats.rename(columns=lambda name: name.replace(f'_{PRIMARY_COHORT}_', '_'))
    stats = stats.drop(columns=['Genes', 'annotation_status', 'CHR', 'MAPINFO_hg19'], errors='ignore')
    ranked = ranked[['CpG_ID', 'group', INTERNAL, 'n_runs']]
    print(len(stats), stats.External_testable.sum())
    table = ranked.merge(stats, on='CpG_ID', how='left', validate='many_to_one')
    pna = table.group.eq('PNA prioritised')
    baseline = set(table.loc[~pna, 'CpG_ID'])
    table['PNA_only'] = pna & ~table.CpG_ID.isin(baseline)
    summary = []
    for threshold in [0.1, 0.2, 0.25, 0.3]:
        result = annotate_candidates(
            table, effect_threshold=threshold, p_value_threshold=0.01, fdr_threshold=0.01
        )
        passed = result.Meets_exploratory_criterion & result.External_testable.eq(True)
        table[f'pass_{threshold:.2f}'] = passed
        for name, mask in [
            ('Seeds', table.group.eq('Seeds')),
            ('NIAPU', table.group.eq('NIAPU alone')),
            ('Union', pna),
            ('Intersection', pna & table.n_runs.eq(5)),
        ]:
            summary.append(
                [
                    threshold,
                    name,
                    mask.sum(),
                    table.loc[mask, 'External_testable'].sum(),
                    (mask & passed).sum(),
                    (mask & passed & table.PNA_only).sum(),
                ]
            )
    summary = pd.DataFrame(
        summary, columns=['threshold', 'group', 'total', 'testable', 'passing', 'PNA_only']
    )
    print(summary.to_string(index=False))
    print(
        table.loc[table.PNA_only & table['pass_0.20'], ['CpG_ID', 'n_runs', EXTERNAL]].to_string(
            index=False
        )
    )
    table.to_csv(data / 'TCGA_BRCA_450K_cpgs.tsv', sep='\t', index=False)
    summary.to_csv(data / 'TCGA_BRCA_450K_summary.tsv', sep='\t', index=False)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', '--folders', nargs='+', type=Path, default=[DEFAULT_FOLDER])
    for folder in parser.parse_args().folder:
        compare(folder.resolve())
