"""Regression checks for seeded negative selection and CpG partitions."""
import random
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from process_raw_illumina_arrays_aml import select_hv_features, partition_probe_features, select_seeded_component


class DeterministicPreprocessingTests(unittest.TestCase):
    def test_seeded_component_skips_tiny_first_and_unseeded_largest(self):
        with tempfile.TemporaryDirectory() as tmp:
            links, genes = Path(tmp)/"links", Path(tmp)/"genes"
            genes.write_text("".join(f"{i} cg{i} {int(i in (0, 3))}\n" for i in range(13)))
            links.write_text("".join(f"{i} {i+1}\n" for i in range(12) if i not in (1, 6)))
            select_seeded_component(links, genes)
            self.assertEqual(links.read_text(), "0 1\n1 2\n2 3\n3 4\n")
            rows = genes.read_text().splitlines()
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[1], "1 cg3 1")

    def test_no_component_for_five_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            links, genes = Path(tmp)/"links", Path(tmp)/"genes"
            genes.write_text("0 cg1 1\n1 cg2 0\n")
            links.write_text("0 1\n")
            with self.assertRaisesRegex(ValueError, "four unlabeled"):
                select_seeded_component(links, genes)

    def setUp(self):
        values = np.random.default_rng(17).uniform(0.05, 0.95, (40, 120))
        self.signals = pd.DataFrame(
            values, columns=[f'cg{i:08d}_GENE' for i in range(120)]
        )
        self.ratios = [0.7, 0.15, 0.15]

    def test_selection_and_partitions_survive_reordering_and_rng_changes(self):
        for method in ('variance', 'mad', 'seurat'):
            with self.subTest(method=method):
                original = select_hv_features(self.signals, 60, method, seed=32)
                random.seed(991)
                np.random.seed(991)
                reordered = select_hv_features(
                    self.signals.sample(frac=1, random_state=8).sample(
                        frac=1, axis=1, random_state=9), 60, method, seed=32
                )
                self.assertEqual(original.columns.tolist(), reordered.columns.tolist())
                self.assertEqual(original.shape[1], 60)
                first = partition_probe_features(
                    original.columns.tolist(), self.ratios, random.Random('32:negative-split'))
                second = partition_probe_features(
                    list(reversed(reordered.columns)), self.ratios, random.Random('32:negative-split'))
                self.assertEqual(first, second)
                smaller = select_hv_features(self.signals, 30, method, seed=32)
                self.assertEqual(smaller.columns.tolist(), original.columns[:30].tolist())

    def test_ties_have_exact_seeded_selection(self):
        tied = pd.DataFrame(np.tile(np.linspace(0.05, 0.95, 40)[:, None], (1, 120)),
                            columns=self.signals.columns)
        for method in ('variance', 'mad', 'seurat'):
            with self.subTest(method=method):
                first = select_hv_features(tied, 60, method, seed=32)
                repeated = select_hv_features(tied, 60, method, seed=32)
                changed = select_hv_features(tied, 60, method, seed=33)
                self.assertEqual(first.shape[1], 60)
                self.assertEqual(first.columns.tolist(), repeated.columns.tolist())
                self.assertNotEqual(first.columns.tolist(), changed.columns.tolist())

    def test_cpg_mappings_stay_together_and_seed_changes_partition(self):
        names = [f'cg{i:08d}_{gene}' for i in range(100) for gene in ('A', 'B')]
        first = partition_probe_features(names, self.ratios, random.Random('32:negative-split'))
        reordered = partition_probe_features(list(reversed(names)), self.ratios,
                                             random.Random('32:negative-split'))
        changed = partition_probe_features(names, self.ratios, random.Random('33:negative-split'))
        self.assertEqual(first, reordered)
        self.assertNotEqual(first, changed)
        owner = {}
        for split, features in first.items():
            for feature in features:
                probe = feature.split('_', 1)[0]
                self.assertEqual(owner.setdefault(probe, split), split)
        self.assertEqual(sum(map(len, first.values())), len(names))


if __name__ == '__main__':
    unittest.main()
