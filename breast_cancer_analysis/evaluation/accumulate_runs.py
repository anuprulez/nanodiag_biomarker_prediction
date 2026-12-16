#!/usr/bin/env python3
"""Create cumulative training and evaluation plots from a dataset's runs/run<number> archives."""
import argparse
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset_configs import downstream_configs
from preprocessing_grid import add_parameter_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/config.yaml')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--rscript')
    parser.add_argument('--refresh-expression', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    add_parameter_arguments(parser)
    args = parser.parse_args()
    config_path = args.config.resolve()
    os.chdir(ROOT/'train_gnn')
    for config in downstream_configs(config_path, args):
        if args.dry_run:
            print(f"Accumulate {config.p_base}runs/run*/generated + evaluation/run* -> {config.p_base}generated")
            continue
        sys.path.insert(0, str(ROOT.parent))
        from reviewer_records import aggregation_snapshot, result_inventory
        from training_runs import completed_runs, prepare_run_layout
        from accumulated_figures import create_groups, ensure_pna_tables
        dataset = Path(config.p_base).resolve()
        prepare_run_layout(dataset, include_results=True)
        output = dataset/'generated'
        runs = completed_runs(dataset)
        models = list(args.models or config.model_type)
        print(f'Accumulating {len(runs)} archives for {models} into {output}')
        for run in runs:
            print(f'Input: {run}')
        before = result_inventory(output)
        if len(runs) == 5 and 'PNA' in models:
            ensure_pna_tables(dataset, runs)
        with aggregation_snapshot(dataset, 'accumulate', runs, output=output):
            from plot_degree_per_soft_label import plot_degree_per_soft_label
            plot_degree_per_soft_label(config)
            from train_gnn.plot_aggregations import plot_cumulative_runs
            plot_cumulative_runs(config, args.models)
            from accumulate_evaluation import accumulate_evaluation
            accumulate_evaluation(config, args.models)
            if len(runs) == 5:
                # The earlier plots modify global seaborn styling. Do not draw
                # their major grid lines across the heatmap numbers.
                import matplotlib.pyplot as plt
                with plt.rc_context({'axes.grid': False}):
                    create_groups(config, runs, models, args)
            else:
                print('Five-run publication figures skipped. Exactly five completed runs are required.')
            for path, state in sorted(result_inventory(output).items()):
                if state != before.get(path):
                    print(f'Saved: {path}')
        print(f'Accumulation complete: {output}')


if __name__ == '__main__':
    main()
