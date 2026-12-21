#!/usr/bin/env python3
"""Prepare complete GSE58477 CpGs with bounded memory."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import tempfile
from geo_common import BASE, matrix_path, read_header, sample_records, beta_rows, valid_betas


def harmonise(data_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = dict(series='GSE58477', dropped_missing=0, retained_cpgs=0)
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        with gzip.open(matrix_path(data_dir, 'GSE58477'), 'rt') as handle:
            samples, metadata = read_header(handle)
            records = sample_records(samples, metadata, 'GSE58477')
            indices = sorted(range(len(samples)), key=lambda i: records[i]['label'])
            selected_records = [records[i] for i in indices]
            controls = sum(row['label'] == '0' for row in records)
            if not 0 < controls < len(samples):
                raise ValueError('Expected both controls and AML samples')
            with gzip.open(Path(tmp) / 'combined_beta.tsv.gz', 'wt', newline='', compresslevel=1) as out:
                writer = csv.writer(out, delimiter='\t', lineterminator='\n')
                writer.writerow(['ID_REF'] + [samples[i] for i in indices])
                for probe, values in beta_rows(handle, len(samples)):
                    if not probe.startswith('cg'):
                        continue
                    if None in valid_betas(values):
                        counts['dropped_missing'] += 1
                        continue
                    writer.writerow([probe] + [values[i] for i in indices])
                    counts['retained_cpgs'] += 1
            if not counts['retained_cpgs']:
                raise ValueError('No complete CpGs remain')
            fields = ['sample_id', 'series', 'group', 'label', 'selected']
            fields += sorted(set().union(*(set(row) for row in records)) - set(fields))
            for filename, rows in [('sample_metadata.tsv', selected_records),
                                   ('all_sample_metadata.tsv', records)]:
                with (Path(tmp) / filename).open('w', newline='') as out:
                    writer = csv.DictWriter(out, fieldnames=fields, delimiter='\t', lineterminator='\n')
                    writer.writeheader()
                    writer.writerows(rows)
            counts.update(healthy_samples=controls, aml_samples=len(samples) - controls,
                          excluded_gse58477_samples=0,
                          missing_policy='drop CpGs missing in any selected sample',
                          normalisation='published GEO beta values; no additional normalisation',
                          batch_correction='none; single series')
            (Path(tmp) / 'harmonisation_report.json').write_text(json.dumps(counts, indent=2) + '\n')
            for filename in ('combined_beta.tsv.gz', 'sample_metadata.tsv',
                             'all_sample_metadata.tsv', 'harmonisation_report.json'):
                (Path(tmp) / filename).replace(output_dir / filename)
    print(json.dumps(counts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=BASE / 'raw/raw')
    parser.add_argument('--output-dir', type=Path, default=BASE / 'raw/harmonised')
    args = parser.parse_args()
    harmonise(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()
