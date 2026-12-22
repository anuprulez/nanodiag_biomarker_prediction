"""Cross-validate fixed PNA consensus sites within GSE63409 by donor."""
import argparse
from pathlib import Path

import pandas as pd
import aml_validation_plots as plots
import evaluate_independent_GSE63409 as geo
from pipeline_support.dataset_configs import downstream_configs
from pipeline_support.seed_inputs import validate_seed_manifest
from post_evaluation_support import analysis, selected_candidates, classifiers, foundations


def discovery_panel(config):
    ranked = plots.pna_rankings(config)
    manifest = pd.read_csv(config.p_split_manifest)
    seeds = set(manifest.loc[manifest.source.eq("seed"), "feature_name"].str.split("_").str[0])
    keep = ranked.group.eq("PNA prioritised") & ranked.n_runs.eq(5) & ~ranked.CpG_ID.isin(seeds)
    from replication_metrics import annotate_candidates
    screen = Path(config.p_base) / "generated/GSE124413/screen.tsv"
    selected = pd.read_table(screen)
    checked = annotate_candidates(selected, plots.EPIC_THRESHOLD, p_value_threshold=.01, fdr_threshold=.01)
    if selected.empty or not checked.Meets_exploratory_criterion.all():
        raise ValueError("Invalid GSE124413 primary panel. Rerun --stage accumulate")
    candidates = ranked.loc[keep, ["CpG_ID", "n_runs", "ranking_score"]]
    if not set(selected.CpG_ID) <= set(candidates.CpG_ID):
        raise ValueError("GSE124413 screen differs from the five-run PNA consensus")
    return selected[["CpG_ID"]].merge(candidates, validate="one_to_one").sort_values("CpG_ID")


def run(config, offline=False):
    validate_seed_manifest(config)
    panel = discovery_panel(config)
    import urllib.request
    import tempfile
    from plot_GSE63409_parts_C_D import main as plot
    source = Path(__file__).parent / "raw/GSE63409_series_matrix.txt.gz"
    if not source.exists():
        if offline:
            raise FileNotFoundError(source)
        source.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            part = Path(tmp) / source.name
            urllib.request.urlretrieve("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63409/matrix/" + source.name, part)
            part.replace(source)
    output = Path(config.p_base).resolve() / "generated"
    group = selected_candidates.group_folder(output, "independent_classification_gse63409")
    # Discovery beta values are used only to audit duplicate profiles.
    original = analysis.read_original(config.p_arrays, set(panel.CpG_ID))[panel.CpG_ID]
    settings = foundations.original_settings(plots.ROOT, config)
    plan = dict(dataset="GSE63409", training="GSE63409", folds=5, grouping="donor", feature_source="GSE58477 PNA consensus screened in GSE124413", min_abs_delta_beta=plots.EPIC_THRESHOLD, max_p=.01, max_fdr=.01, features=panel.CpG_ID.tolist(),
                threshold=0.5, model_settings={name: settings[name]["parameters"] if name in settings
                                              else classifiers.PARAMETERS[name] for name in geo.MODELS})
    x, meta = geo.prepare(original, group, plan, source)
    panel["measured"] = panel.CpG_ID.isin(x.columns)
    panel.to_csv(group / "data/discovery_panel.tsv", sep="\t", index=False)
    geo.evaluate(group, plan, x, meta)
    plot(group)
    predictions = pd.read_table(group / "cross_validation/out_of_fold_predictions.tsv")
    fig = plots.discrimination(predictions, "GSE63409", len(x.columns), "Five-fold donor-grouped CV · 74 specimens from 20 donors")
    plots.publication.save_publication(fig, group, "GSE63409_CV_ROC_PR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config, = downstream_configs(args.folder.resolve() / "config.yaml")
    run(config, args.offline)
