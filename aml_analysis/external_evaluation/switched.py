"""Rebuild AML figures with GSE63409 for screening and GSE124413 for classification."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
from pipeline_support.dataset_configs import downstream_configs
from pipeline_support.training_runs import completed_runs
from post_evaluation_support.selected_candidates import group_run_plots, consensus
import gse63409 as donors


def tables(config, runs, output, *, reference=donors):
    import compare_predictions as cp
    from accumulate_evaluation import accumulate_evaluation

    reference.ensure_reference(offline=True)
    stats = pd.read_table(reference.RESULTS / "shared_cpg_statistics.tsv")
    stats_columns = [f"{group}_{reference.SERIES}_{field}" for group in ("Healthy","AML") for field in ("mean_beta","SD","n")] + [cp.EXTERNAL_DELTA]
    ann = pd.read_table(
        ROOT / "raw/GPL13534_probe_annotation.tsv", usecols=["ID", "UCSC_RefGene_Name"]
    )
    stats["External_genes"] = stats["Genes"] if "Genes" in stats else stats.CpG_ID.map(ann.set_index("ID").UCSC_RefGene_Name)
    stats = stats.set_index("CpG_ID")
    for run in runs:
        dest = output / "evaluation" / run.name
        dest.mkdir(exist_ok=True, parents=True)
        for model in config.model_type:
            frames = []
            for group, _, filename, _ in cp.GROUPS:
                path = run / "generated/data" / filename.replace("PNA", model)
                frame = cp.read_predictions(path, group)
                if group == "negative":
                    frame = frame.loc[frame.pred_labels.eq(5)].copy()
                frames.append(frame)
            internal = cp.internal_statistics(
                frames,
                config.p_combined_pos_neg_signals,
                config.p_sample_metadata,
                config.p_arrays,
            )
            external = stats.loc[
                stats.index.intersection(internal.CpG_ID)
            ].reset_index()
            suffix = model + "_" + output.parent.name.removeprefix("data_")
            cp.comparison_tables(
                frames, internal, external, dest, suffix, stats_columns=stats_columns
            )
            print(run.name, model, flush=True)
    accumulate_evaluation(config, runs=runs, accession=reference.SERIES)


def training(config, runs, output):
    from plot_degree_per_soft_label import plot_degree_per_soft_label
    from train_gnn.plot_aggregations import plot_cumulative_runs
    from accumulated_figures import training_summary

    (output / "plots").mkdir(exist_ok=True)
    for run in runs:
        subprocess.run(
            [sys.executable, str(ROOT / "train_gnn/replot_run.py"), str(run)],
            check=True,
        )
        for plot in (run / "generated/plots").glob("*.pdf"):
            shutil.copyfile(plot, output / "plots" / plot.name)
    plot_degree_per_soft_label(config)
    plot_cumulative_runs(config, None, runs=runs)
    training_summary(output.parent, runs, config.model_type)
    group_run_plots(output, config.model_type)


def screen(config, runs, output):
    import aml_validation_plots as plots
    from replication_metrics import annotate_candidates, EXTERNAL, INTERNAL

    base = output / donors.SERIES
    base.mkdir(exist_ok=True)
    panel = consensus(output, output.parent, runs, "AML")
    ranked = plots.rankings(config)
    stats = pd.read_table(donors.RESULTS / "shared_cpg_statistics.tsv")
    stats = stats.loc[stats.CpG_ID.isin(ranked.CpG_ID)]
    selected = ranked.loc[
        ranked.group.eq(plots.GROUPS[-1]) & ranked.n_runs.eq(5)
    ].merge(stats, on="CpG_ID", validate="one_to_one")
    selected = annotate_candidates(
        selected, 0.20, p_value_threshold=0.01, fdr_threshold=0.01
    )
    selected = selected.loc[selected.Meets_exploratory_criterion].copy()
    if not len(selected) or set(panel.CpG_ID) != set(selected.CpG_ID):
        raise ValueError("GSE63409 panel mismatch")
    selected["Internal_delta_beta"] = selected[INTERNAL]
    selected["External_delta_beta"] = selected[EXTERNAL]
    selected.to_csv(base / "screen.tsv", sep="\t", index=False)
    return base, selected, stats


def comparisons(config, runs, output):
    from switched_report import comparisons as draw

    draw(output / donors.SERIES)


def report(config, runs, output):
    from switched_report import report as draw

    draw(config, *screen(config, runs, output))


def classify(config, runs, output):
    from switched_classification import classify as fit

    screen(config, runs, output)
    fit(config, runs, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument(
        "stage",
        choices=["training", "tables", "report", "comparisons", "classify", "all"],
    )
    args = parser.parse_args()
    folder = args.folder.resolve()
    os.chdir(ROOT / "train_gnn")
    (config,) = downstream_configs(folder / "config.yaml")
    runs = completed_runs(folder)
    if [r.name for r in runs] != [f"run{i}" for i in range(1, 6)]:
        raise ValueError("Expected five discovery archives")
    output = folder / "generated"
    for stage in (training, tables, report, comparisons, classify):
        if args.stage in ("all", stage.__name__):
            stage(config, runs, output)


if __name__ == "__main__":
    main()
