"""Regression checks for the curated GEO / Supplementary Table 3 join."""
import csv
import gzip
from pathlib import Path
import tempfile
import unittest

import gse152710 as geo


class CohortTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name)
        with geo.MAP.open() as f:
            self.mapping = list(csv.DictReader(f, delimiter='\t'))
        # A change in the diagnosis crosswalk requires review against Table 3.
        cases = {r['beta_column'] for r in self.mapping if r['group'] == 'secondary_AML'}
        self.assertEqual(cases, {f'{i}R' for i in (
            130, 4, 7, 132, 133, 134, 17, 20, 136, 29, 142, 40, 143,
            48, 145, 147, 149, 72, 150, 153, 155, 157, 158, 119, 122)})
        self.metadata()

    def metadata(self, case_time='DX'):
        with gzip.open(self.raw / geo.METADATA, 'wt') as f:
            writer = csv.writer(f, delimiter='\t')
            for key, col in [('geo_accession', 'GSM'), ('title', 'GEO_title'), ('description', 'beta_column')]:
                writer.writerow(['!Sample_' + key] + [r[col] for r in self.mapping] +
                                [f'other{i}' for i in range(131)])
            writer.writerow(['!Sample_platform_id'] + ['GPL13534']*166)
            writer.writerow(['!Sample_characteristics_ch1'] + ['tissue: bone marrow aspirate']*166)
            writer.writerow(['!Sample_characteristics_ch1'] +
                            ['time afer diagnosis: ' + ('CTR' if r['group']=='healthy' else case_time)
                             for r in self.mapping] + ['other']*131)

    def test_select_by_column_without_mds_or_detection_values(self):
        records = geo.samples(self.raw)
        self.assertEqual([r['label'] for r in records], [0]*10 + [1]*25)
        names = ['other'] + [r['beta_column'] for r in reversed(records)]
        with gzip.open(self.raw / geo.MATRIX, 'wt') as f:
            writer = csv.writer(f, delimiter='\t')
            writer.writerow(['ID_REF'] + names + [n+'_detect_pval' for n in names])
            writer.writerow(['cg123', '1'] + ['.8']*25 + ['.2']*9 + ['NA'] + ['0']*36)
        self.assertEqual(dict(geo.beta_rows(self.raw, records)),
                         {'cg123': [None] + [.2]*9 + [.8]*25})

    def test_reject_followup(self):
        self.metadata('3-5M')
        with self.assertRaisesRegex(ValueError, 'metadata mismatch'):
            geo.samples(self.raw)
