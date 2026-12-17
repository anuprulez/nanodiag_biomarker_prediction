"""Successful-run preservation and cumulative numeric/plot integration."""
import json
from pathlib import Path
import tempfile
import unittest
from omegaconf import OmegaConf
from training_runs import archive_training_run, completed_runs


class TrainingRunTests(unittest.TestCase):
    def test_only_current_outputs_are_archived(self):
        from training_runs import training_outputs
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            generated = folder/'generated'
            custom = folder/'external'
            for root in (generated, custom):
                (root/'plots').mkdir(parents=True)
                (root/'optuna').mkdir()
                (root/'plots/old.pdf').write_text('old')
                (root/'metrics.json').write_text('old')
            cfg = OmegaConf.create(dict(model_type=['PNA'], p_generated_files=str(custom)))
            log = folder/'train.log'
            log.with_suffix('.utc.log').write_text('first UTC log')
            log.write_text('training')
            before = training_outputs(folder, cfg)
            for root in (generated, custom):
                (root/'plots/new.pdf').write_text('new')
                (root/'metrics.json').write_text('updated')
                (root/'optuna/study.db').write_text('tuning')
            for name in ('runs', 'logs'):
                (generated/name).mkdir()
                (generated/name/'unrelated').write_text('exclude')
            archive = archive_training_run(folder, cfg, log, before=before)/'generated'
            for name in ('runs', 'logs'):
                self.assertTrue((folder/name).samefile(generated/name))
                self.assertFalse((archive/name).exists())
            for root in (archive, archive/'custom/PNA'):
                self.assertEqual((root/'metrics.json').read_text(), 'updated')
                self.assertTrue((root/'plots/new.pdf').is_file())
                self.assertFalse((root/'plots/old.pdf').exists())
                self.assertFalse((root/'optuna').exists())
            self.assertTrue((generated/'plots/old.pdf').is_file())

    def test_shared_seed_schedule_for_all_models_and_retries(self):
        from training_runs import set_training_seeds
        from train_gnn.model_settings import apply_model_settings
        models = ['PNA', 'GCN', 'GraphSAGE', 'GATv2', 'GraphTransformer', 'TabPFN', 'TabICL', 'XGBoost']
        config = OmegaConf.create(dict(SEED=32, model_type=models,
            model_overrides={model: {'SEED': 999} for model in models}))
        for number, seed in [(1, 82), (2, 92), (2, 92), (3, 102), (4, 112), (5, 122),
                             (6, 82), (7, 92), (8, 102), (9, 112), (10, 122)]:
            set_training_seeds(config, number)
            self.assertEqual(config.graph_sampling_seed, 32)
            self.assertEqual({apply_model_settings(config, model).SEED for model in models}, {seed})

    def test_training_seeds(self):
        from training_runs import set_training_seeds, next_run_number
        from train_gnn.model_settings import apply_model_settings
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(next_run_number(tmp), 1)
            (Path(tmp)/'runs/run5').mkdir(parents=True)
            self.assertEqual(next_run_number(tmp), 6)
        for number, models in [(1, ['GCN', 'XGBoost']), (6, ['XGBoost', 'GCN']), (6, ['GCN'])]:
            config = OmegaConf.create(dict(SEED=32, model_type=models,
                model_overrides={'GCN': {'SEED': 999, 'hidden_dim': 64}}))
            set_training_seeds(config, number)
            gcn = apply_model_settings(config, 'GCN')
            self.assertEqual(gcn.SEED, 82)  # Runs 1 and 6 start a five-run cycle.
            self.assertEqual(gcn.graph_sampling_seed, 32)
            self.assertEqual(gcn.hidden_dim, 64)
            if 'XGBoost' in models:
                self.assertEqual(apply_model_settings(config, 'XGBoost').SEED, gcn.SEED)

    def test_comparison_routes_saved_and_current_artifacts(self):
        from unittest.mock import patch
        from external_evaluation import run_comparisons as runner
        import os
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            generated = folder/'generated'
            generated.mkdir()
            log = folder/'train.log'
            log.with_suffix('.utc.log').write_text('first UTC log')
            log.write_text('train')
            cfg = OmegaConf.create(dict(config_scope='dataset', p_base=str(folder)+'/',
                p_generated_files=str(generated)+'/', p_arrays=str(folder/'matrix.tsv'), p_sample_metadata=str(folder/'metadata.tsv'),
                model_type=['PNA'], model_overrides={}))
            OmegaConf.save(cfg, folder/'config.yaml')
            archive_training_run(folder, cfg, log, before={})
            cwd = Path.cwd()
            try:
                for flag in [[], ['--run', '1'], ['--run', 'run1']]:
                    with patch.object(runner.sys, 'argv', ['run_comparisons.py', '--dry-run', *flag]), \
                         patch.object(runner, 'downstream_configs', return_value=[cfg]), \
                         patch('builtins.print') as printed:
                        runner.main()
                    command = printed.call_args_list[0].args[0]
                    expected = folder/'generated/runs/run1/generated' if flag else generated
                    self.assertIn('--generated-dir '+str(expected), command)
                    expected_output = folder/'evaluation/run1' if flag else folder/'evaluation'
                    self.assertIn('--output '+str(expected_output)+' ', command)
            finally:
                os.chdir(cwd)
            from training_runs import comparison_run, run_name
            with self.assertRaises(FileNotFoundError):
                comparison_run(folder, 'run2')
            with self.assertRaises(ValueError):
                run_name('../run1')

    def test_boxplots_cover_heatmap_metrics_and_models(self):
        from train_gnn.plot_gnn import MODEL_COMPARISON_METRICS
        from train_gnn.plot_aggregations import plot_metric_boxplots
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = OmegaConf.create({'p_data': str(folder/'data'),
                                    'p_plot': str(folder/'plots'), 'dpi': 40})
            records = {'PNA': [{key: .6 for key in MODEL_COMPARISON_METRICS},
                               {key: [.7, .8] for key in MODEL_COMPARISON_METRICS}],
                       'GCN': [{key: .5 for key in MODEL_COMPARISON_METRICS}]}
            records['GCN'][0]['te_precision'] = None
            frame = plot_metric_boxplots(records, {'PNA': ['run1', 'run2'], 'GCN': ['run2']}, cfg)
            self.assertEqual(set(frame.metric), set(MODEL_COMPARISON_METRICS))
            self.assertEqual(frame.model.unique().tolist(), ['PNA', 'GCN'])
            self.assertEqual(len(frame), 3*len(MODEL_COMPARISON_METRICS)-1)
            self.assertEqual(frame.loc[(frame.model=='PNA') & (frame.run=='run2'), 'value'].tolist(),
                             [.8]*len(MODEL_COMPARISON_METRICS))
            self.assertTrue((folder/'data/accuracy_metrics_by_run.csv').is_file())
            for metric in MODEL_COMPARISON_METRICS:
                for suffix in ['png', 'pdf']:
                    self.assertTrue((folder/f'plots/boxplot_{metric}_across_runs.{suffix}').is_file())

    def test_five_run_cpg_venn_deduplicates_gene_annotations(self):
        from train_gnn.plot_aggregations import plot_likely_positive_cpg_overlap
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            runs = []
            for i in range(1, 6):
                run = folder/f'run{i}'
                generated = run/'generated'
                generated.mkdir(parents=True)
                (run/'run.json').write_text(json.dumps({'models': ['PNA']}))
                names = ['cg00000001_A', 'cg00000001_B']
                if i <= 2:
                    names.append('cg00000002_X')
                if i == 5:
                    names.append('cg00000003_Y')
                pd.DataFrame({'test_gene_names': names, 'pred_labels': [2]*len(names)}).to_csv(
                    generated/'pred_likely_pos_aml_PNA.csv', index=False)
                runs.append(run)
            output = folder/'output'
            summary = plot_likely_positive_cpg_overlap(runs, output, dpi=50)
            self.assertEqual(summary['union_cpgs'], 3)
            self.assertEqual(summary['common_to_all_runs'], 1)
            membership = pd.read_csv(output/'data/PNA_likely_positive_cpg_membership.csv')
            self.assertEqual(membership.n_runs.tolist(), [5, 2, 1])
            self.assertEqual(membership.runs.tolist(),
                             ['run1;run2;run3;run4;run5', 'run1;run2', 'run5'])
            for extension in ('png', 'pdf'):
                self.assertTrue((output/f'plots/PNA_likely_positive_cpg_overlap_venn.{extension}').is_file())

    def test_archives_and_variable_epoch_aggregation(self):
        from train_gnn.plot_aggregations import plot_cumulative_runs
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = folder/'generated/data'
            data.mkdir(parents=True)
            log = folder/'train.log'
            log.with_suffix('.utc.log').write_text('first UTC log')
            log.write_text('first training log')
            cfg = OmegaConf.create(dict(p_base=str(folder)+'/', model_type=['PNA'],
                                        p_generated_files=str(folder/'generated')+'/', n_edges=10, n_epo=3, dpi=72))
            for score, history in [(.5, [1., 2., 3.]), (.9, [3.])]:
                (data/'all_metrics_PNA.json').write_text(json.dumps(dict(
                    best_val_acc=score, te_acc=score, tr_acc=[score]*len(history), val_acc=[score]*len(history), tr_loss=history)))
                names = ['cg00000001_GENE_A', 'cg00000001_GENE_B',
                         'cg00000002_X' if score == .5 else 'cg00000003_Y']
                (data/'pred_likely_pos_aml_PNA.csv').write_text(
                    'test_gene_names\tpred_labels\n' + ''.join(f'{name}\t2\n' for name in names))
                archive_training_run(folder, cfg, log, before={})
                log.write_text('second training log')
                log.with_suffix('.utc.log').write_text('second UTC log')
            self.assertEqual([p.name for p in completed_runs(folder)], ['run1', 'run2'])
            for n, label in [(1, 'first'), (2, 'second')]:
                logs = folder/'generated/runs'/f'run{n}'/'logs'
                self.assertEqual((logs/'train.utc.log').read_text(), f'{label} UTC log')
                self.assertEqual((logs/'train.log').read_text(), f'{label} training log')
            output = plot_cumulative_runs(cfg)
            self.assertEqual(output, folder/'generated')
            overlap = json.loads((output/'data/PNA_likely_positive_cpg_overlap.json').read_text())
            self.assertEqual(overlap['union_cpgs'], 3)
            self.assertEqual(overlap['common_to_all_runs'], 1)
            counts = pd.read_csv(output/'data/PNA_likely_positive_cpg_overlap_counts.csv')
            self.assertEqual(counts.unique_cpgs.tolist(), [2, 1])
            self.assertTrue((output/'plots/PNA_likely_positive_cpg_overlap_pie.png').is_file())
            self.assertTrue((output/'plots/PNA_likely_positive_cpg_overlap_pie.pdf').is_file())
            for extension in ('png', 'pdf'):
                self.assertTrue((output/f'plots/PNA_likely_positive_cpg_overlap_venn.{extension}').is_file())
            summary = pd.read_csv(output/'data/metrics_mean_std.csv')
            self.assertAlmostEqual(summary.iloc[0]['mean'], .7)
            curve = pd.read_csv(output/'data/PNA_tr_loss_mean_std.csv')
            self.assertEqual(curve.n_runs.tolist(), [2, 1, 1])
            self.assertEqual(curve['mean'].tolist(), [2., 2., 3.])
            self.assertTrue((output/'plots/radar_mean_metrics.pdf').is_file())
            self.assertTrue(list((output/'plots').glob('Heatmap*.pdf')))
            self.assertTrue((output/'plots/boxplot_te_acc_across_runs.pdf').is_file())


if __name__ == '__main__':
    unittest.main()
