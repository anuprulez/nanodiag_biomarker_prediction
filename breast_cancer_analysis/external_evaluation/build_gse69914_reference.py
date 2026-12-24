"""Build a breast cancer replication reference from the GSE69914 Series Matrix."""
import argparse
from pathlib import Path

from compare_gse69914 import ACCESSION, ROOT, cohort
from reference_tables import write_reference

HERE = ROOT/'external_evaluation'
RESULTS = HERE/'results'/ACCESSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, default=HERE/'raw'/f'{ACCESSION}_series_matrix.txt.gz')
    parser.add_argument('--output-dir', type=Path, default=RESULTS)
    args = parser.parse_args()
    metadata, stats, _ = cohort(args.matrix, set())
    metadata['label'] = metadata.status.map({0: 0, 2: 1}).astype('Int64')
    write_reference(args.matrix, args.output_dir, ACCESSION, metadata, stats, 'GPL16304')


if __name__ == '__main__':
    main()
