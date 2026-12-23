"""Read the UCSC Xena TCGA-BRCA 450K matrix and build the BC reference."""

from pathlib import Path

import numpy as np
import pandas as pd

from reference_tables import write_reference
from replication_metrics import EXTERNAL, PRIMARY_COHORT, external_inference

HERE = Path(__file__).resolve().parent
MATRIX = HERE / 'raw/TCGA-BRCA.450.gz'
REFERENCE = HERE / 'results' / PRIMARY_COHORT
URL = 'https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/HumanMethylation450.gz'


def cohort(matrix=MATRIX):
    """Exclude metastases and compute sample counts and beta moments per CpG."""
    if not matrix.is_file():
        raise FileNotFoundError(f'Download {URL} to {matrix}')
    samples = pd.read_table(matrix, nrows=0).columns[1:]
    groups = {
        'BC': samples[samples.str.endswith('-01')],
        'Healthy': samples[samples.str.endswith('-11')],
    }
    if len(groups['BC']) != 785 or len(groups['Healthy']) != 98:
        raise ValueError('Expected 785 primary tumors and 98 normal samples')
    samples = samples[samples.str.endswith(('-01', '-11'))]
    metadata = pd.DataFrame(
        {
            'sample_id': samples,
            'series': PRIMARY_COHORT,
            'label': samples.str.endswith('-01').astype(int),
        }
    )
    metadata['group'] = metadata.label.map({1: 'Primary tumor', 0: 'Solid tissue normal'})
    metadata['included'] = True

    chunks = []
    for block in pd.read_table(matrix, index_col=0, chunksize=5000):
        block = block.loc[block.index.str.fullmatch(r'cg[0-9]+')]
        if block.empty:
            continue
        stats = pd.DataFrame(index=block.index)
        for prefix, columns in groups.items():
            group = block[columns]
            values = group.to_numpy(dtype=float)
            if np.nanmin(values) < 0 or np.nanmax(values) > 1:
                raise ValueError('TCGA beta values outside [0, 1]')
            stats[f'{prefix}_n'] = group.count(axis=1)
            stats[f'{prefix}_mean_beta'] = group.mean(axis=1)
            stats[f'{prefix}_SD'] = group.std(axis=1)
        chunks.append(stats)
    stats = pd.concat(chunks, verify_integrity=True).rename_axis('CpG_ID').reset_index()
    stats[EXTERNAL] = stats.BC_mean_beta - stats.Healthy_mean_beta
    return metadata, external_inference(stats, healthy='Healthy', cancer='BC')


def main(matrix=MATRIX, output=REFERENCE):
    metadata, stats = cohort(matrix)
    columns = {}
    for prefix in ('Healthy', 'BC'):
        for field in ('mean_beta', 'SD', 'n'):
            columns[f'{prefix}_{field}'] = f'{prefix}_{PRIMARY_COHORT}_{field}'
    write_reference(
        matrix,
        output,
        PRIMARY_COHORT,
        metadata,
        stats.rename(columns=columns),
        'Illumina HumanMethylation450',
    )


if __name__ == '__main__':
    main()
