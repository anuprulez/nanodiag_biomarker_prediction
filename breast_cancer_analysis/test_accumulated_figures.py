"""Small offline checks for the five-run publication stage."""
from datetime import datetime
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external_evaluation.accumulated_figures import group_folder, group_run_plots, validate_panel
from reviewer_records import training_log


class PublicationTests(unittest.TestCase):
    def test_group_only_selected_run_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'generated'
            for part, extension in [('data', 'csv'), ('plots', 'png')]:
                (output/part).mkdir(parents=True)
                for stem in ('degree_per_soft_label', 'PNA_likely_positive_cpg_overlap_counts'):
                    (output/part/f'{stem}.{extension}').write_text(stem)
            group_run_plots(output, ['GCN'])
            self.assertFalse((output/'pna_cpg_overlap').exists())
            group_run_plots(output, ['PNA'])
            self.assertFalse((output/'training_validation_accuracy').exists())
            self.assertFalse((output.parent/'pna_cpg_overlap').exists())
            for group in ('probe_degree_by_soft_label', 'pna_cpg_overlap'):
                for part in ('data', 'plots'):
                    path, = (output/group/part).iterdir()
                    self.assertEqual(path.read_text(), path.stem)

    def test_strict_external_filters(self):
        row = dict(CpG_ID='cg00001001', n_runs=5, Internal_delta_beta=-.01,
                   External_delta_beta=-.30, External_p_value=.009, External_FDR=.009)
        validate_panel(pd.DataFrame([row]))
        for field, value in [('n_runs', 4), ('External_delta_beta', -.299),
                             ('Internal_delta_beta', 0), ('Internal_delta_beta', .1),
                             ('External_p_value', .01), ('External_FDR', .01)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_panel(pd.DataFrame([{**row, field: value}]))
        with self.assertRaises(ValueError):
            validate_panel(pd.DataFrame([row, row]))

    def test_group_paths_are_direct_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'generated'
            name = 'external_delta_beta'
            group = group_folder(output, name)
            group_folder(output, name)
            for part in ('data', 'plots'):
                self.assertTrue((group/part).is_dir())
            self.assertEqual(group, output/name)
            self.assertFalse(group.is_symlink())
            self.assertFalse((output/'accumulated_results').exists())

    def test_utc_log_captures_output_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/'accumulate.log'
            with training_log(log, timestamp_only=True) as stream:
                stream.write(b'Saved: /path/data/file.tsv\nSaved: /path/plots/file.pdf\n')
            lines = log.read_text().splitlines()
            self.assertEqual(len(lines), 4)
            self.assertEqual([p.name for p in log.parent.iterdir()], ['accumulate.log'])
            for line in lines:
                self.assertIsNotNone(datetime.fromisoformat(line.split()[0]).tzinfo)
