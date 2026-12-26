#!/usr/bin/env python3
"""Create cumulative training and evaluation plots from a dataset's runs/run<number> archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import shutil
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline_support.dataset_configs import downstream_configs
from pipeline_support.preprocessing_grid import add_parameter_arguments


def ensure_archived_evaluations(config, models=None, reference=None):
    """Build missing evaluation tables from each immutable training archive."""
    from pipeline_support.training_runs import completed_runs, comparison_run, archived_generated_root
    from train_gnn.model_settings import apply_model_settings
    folder = Path(config.p_base).resolve()
    runs = completed_runs(folder)
    if not runs:
        raise FileNotFoundError(f'{folder}: no completed training archives; run --stage train first')
    selected = list(models or config.model_type)
    suffix_tail = folder.name.removeprefix('data_')
    jobs = []
    for run in runs:
        _, archived, available = comparison_run(folder, run.name)
        for model in selected:
            if model not in available:
                continue
            output = folder/'evaluation'/run.name
            required = [output/f'{stem}_{model}_{suffix_tail}.tsv' for stem in
                        ('summary', 'criterion_sensitivity', 'likely_positive_all_predictions',
                         'likely_positive_common_unique_cpgs', 'negative_common_unique_cpgs')]
            manifest = run/'run.json'
            current_cohort = True
            if reference is not None and required[-1].is_file():
                with required[-1].open() as f:
                    current_cohort = 'Healthy_GSE124413_n' in f.readline()
            if current_cohort and all(path.is_file() and (reference is None or
                    path.stat().st_mtime_ns >= reference.stat().st_mtime_ns) and (not manifest.is_file() or
                    path.stat().st_mtime_ns >= manifest.stat().st_mtime_ns) for path in required):
                continue
            current = apply_model_settings(archived, model)
            generated = archived_generated_root(folder, run, current, model)
            command = [sys.executable, str(ROOT/'external_evaluation/compare_predictions.py'),
                       '--data', str(folder), '--config', str(run/'config.yaml'),
                       '--matrix', str(Path(current.p_arrays).resolve()),
                       '--metadata', str(Path(current.p_sample_metadata).resolve()),
                       '--generated-dir', str(generated), '--output', str(output),
                       '--model', model, '--tables-only']
            jobs.append((run.name, model, command, required))

    def rebuild(job):
        run_name, model, command, required = job
        print(f'{run_name}/{model}: rebuilding archived evaluation tables', flush=True)
        subprocess.run(command, check=True)
        if not all(path.is_file() for path in required):
            raise RuntimeError(f'{run_name}/{model}: comparison did not produce required tables')

    # Each child writes separate run/model files. Bound parallel reads of the full array.
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(rebuild, jobs))
    rebuilt = len(jobs)
    print(f'Archived evaluation tables ready ({len(runs)} runs; {rebuilt} rebuilt)', flush=True)
    return rebuilt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/config.yaml')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--replot', action='store_true',
                        help='Redraw archived runs and reuse verified GSE63409 fold predictions')
    parser.add_argument('--refresh-expression', action='store_true')
    parser.add_argument('--rscript')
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
        from experiment_records import result_inventory
        from pipeline_support.training_runs import completed_runs, prepare_run_layout
        from post_evaluation_support.feature_importance import refresh_feature_importance_titles
        from post_evaluation_support.selected_candidates import group_run_plots
        from plot_degree_per_soft_label import plot_degree_per_soft_label
        from train_gnn.plot_aggregations import plot_cumulative_runs, plot_likely_positive_cpg_overlap
        from accumulate_evaluation import accumulate_evaluation
        from accumulated_figures import create_groups, evaluation_runs, training_summary
        dataset = Path(config.p_base).resolve()
        prepare_run_layout(dataset, include_results=True)
        output = dataset/'generated'
        archives = completed_runs(dataset)
        models = list(args.models or config.model_type)
        runs = archives or evaluation_runs(output, models)
        by_name = {run.name: run for run in runs}
        manuscript_names = [f'run{i}' for i in range(1, 6)]
        manuscript_runs = [by_name[name] for name in manuscript_names if name in by_name]
        figure_runs = manuscript_runs if len(manuscript_runs) == 5 else runs
        print(f'Figure inputs: {", ".join(run.name for run in figure_runs)}', flush=True)
        before = result_inventory(output)
        if args.replot:
            if len(manuscript_runs) != 5 or args.models or not archives:
                parser.error("--replot requires complete archives and all models")
            (output / "plots").mkdir(exist_ok=True)
            for run in figure_runs:
                subprocess.run([sys.executable, str(ROOT / "train_gnn/replot_run.py"), str(run)],
                               check=True)
            # For filenames shared across runs, the latest archive supplies the flat copy.
            for run in figure_runs:
                for plot in (run / "generated/plots").glob("*.pdf"):
                    target = output / "plots" / plot.name
                    if target.is_file() and not target.is_symlink():
                        shutil.copyfile(plot, target)
        refresh_feature_importance_titles(output, 'AML', config.get('dpi', 300))
        if not args.models:
            from post_evaluation_support.publish_figures import DATASET, prepare_macro, render_manuscript_genomic_context
            if dataset.name == DATASET.get(dataset.parent.name):
                render_manuscript_genomic_context(dataset)
                try:
                    prepare_macro(dataset)
                except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as error:
                    print(f'Preprocessing macro-F1 figure unavailable: {error}', flush=True)

        plot_degree_per_soft_label(config)
        if archives:
            plot_cumulative_runs(config, args.models, runs=figure_runs)
            training_summary(dataset, figure_runs, models)
        elif 'PNA' in models:
            suffix = 'PNA_' + dataset.name.removeprefix('data_')
            plot_likely_positive_cpg_overlap(figure_runs, output, config.get('dpi', 200), suffix)
        if archives:
            ensure_archived_evaluations(config, args.models,
                                        ROOT/'external_evaluation/results/shared_cpg_statistics.tsv')
        if figure_runs != runs:
            cumulative = output/'all_runs'
            plot_cumulative_runs(config, args.models, runs=runs, output=cumulative)
            accumulate_evaluation(config, args.models, runs=runs, output=cumulative/'evaluation_summary')
        accumulate_evaluation(config, models if archives else ['PNA'], runs=figure_runs)
        grouped_models = models if archives or (output/'plots/GNN_accuracy_mean_std_composite.pdf').is_file() else ['PNA']
        group_run_plots(output, grouped_models)
        if len(manuscript_runs) == 5:
            import matplotlib.pyplot as plt
            with plt.rc_context({'axes.grid': False}):
                create_groups(config, manuscript_runs, models, args)
        else:
            print('Manuscript candidate figures require completed runs 1–5.', flush=True)
        for path, state in sorted(result_inventory(output).items()):
            if state != before.get(path):
                print(f'Saved: {path}')
        print(f'Accumulation complete: {output}')


if __name__ == '__main__':
    main()
