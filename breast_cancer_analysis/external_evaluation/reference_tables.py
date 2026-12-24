"""Write and validate the annotated BC reference tables for a cohort."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geo_common import annotations
from replication_metrics import EXTERNAL, external_inference

HERE = Path(__file__).resolve().parent


def write_group_statistics(output, pairs, accession):
    for label in ('Healthy', 'BC'):
        prefix = f'{label}_{accession}'
        fields = {f'{prefix}_{name}': name for name in ('mean_beta', 'SD', 'n')}
        columns = ['CpG_ID', 'Gene', 'CpG_Gene', *fields, 'CHR', 'MAPINFO_hg19']
        pairs[columns].rename(columns=fields).to_csv(
            output / f'{prefix}_cpg_gene_statistics.tsv', sep='\t', index=False
        )


def write_reference(matrix, output, accession, metadata, stats, platform):
    output.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output / 'sample_metadata.tsv', sep='\t', index=False)
    annotation = pd.DataFrame.from_dict(annotations(matrix.parent), orient='index')
    annotation.index.name = 'CpG_ID'
    statistics = stats.drop(
        columns=[
            'External_p_value',
            'External_FDR',
            'External_CI95_low',
            'External_CI95_high',
            'External_testable',
        ]
    )
    statistics = statistics.merge(
        annotation.reset_index(), on='CpG_ID', how='left', validate='one_to_one'
    )
    statistics['genes'] = statistics.genes.map(
        lambda genes: genes if isinstance(genes, list) else []
    )
    statistics['Genes'] = statistics.genes.str.join(';')
    statistics['annotation_status'] = np.where(
        statistics.Genes.eq(''), 'unannotated', 'gene_associated'
    )
    statistics = statistics.rename(columns={'MAPINFO': 'MAPINFO_hg19'})
    statistics.drop(columns='genes').to_csv(
        output / 'shared_cpg_statistics.tsv', sep='\t', index=False
    )
    pairs = statistics.explode('genes').rename(columns={'genes': 'Gene'})
    pairs['Gene'] = pairs.Gene.fillna('')
    pairs['CpG_Gene'] = np.where(pairs.Gene.eq(''), '', pairs.CpG_ID + '_' + pairs.Gene)
    pairs.drop(columns=['Genes', 'annotation_status']).to_csv(
        output / 'cpg_gene_beta_comparison.tsv', sep='\t', index=False
    )
    write_group_statistics(output, pairs, accession)
    check = pd.read_table(output / 'shared_cpg_statistics.tsv')
    inferred = external_inference(check)
    np.testing.assert_allclose(inferred.External_FDR, stats.External_FDR, atol=1e-10, rtol=0)
    if pairs.duplicated(['CpG_ID', 'Gene']).any() or set(pairs.CpG_ID) != set(stats.CpG_ID):
        raise ValueError('CpG–gene comparison does not match the complete reference universe')
    with matrix.open('rb') as source:
        checksum = hashlib.file_digest(source, 'sha256').hexdigest()
    report = dict(
        accession=accession,
        source=str(matrix.resolve()),
        source_sha256=checksum,
        group_counts=metadata.groupby('group').size().to_dict(),
        healthy=int(metadata.label.eq(0).sum()),
        breast_cancer=int(metadata.label.eq(1).sum()),
        shared_cpgs=len(stats),
        testable_cpgs=int(inferred.External_testable.sum()),
        cpg_gene_rows=len(pairs),
        effect=EXTERNAL,
        FDR='BH across the full measured CpG universe',
        platform=platform,
        gene_annotation='GPL13534 RefGene, matched by CpG ID',
    )
    (output / 'analysis_report.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'validation_report.json').write_text(
        json.dumps(
            dict(
                passed=True,
                shared_cpgs_checked=len(check),
                cpg_gene_rows_checked=len(pairs),
                fdr_recomputed=True,
                source_sha256=checksum,
            ),
            indent=2,
        )
        + '\n'
    )
    print(json.dumps(report, indent=2), flush=True)
