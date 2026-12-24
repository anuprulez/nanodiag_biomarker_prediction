"""Cross-validate fixed PNA consensus sites within GSE63409 by donor."""
import argparse
import json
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
    screen = Path(config.p_base) / "generated/consensus_delta_beta/data/screen.tsv"
    selected = pd.read_table(screen)
    if "Healthy_GSE124413_n" not in selected or "AML_GSE124413_n" not in selected:
        raise ValueError("Expected GSE124413 screening statistics")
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
    group = selected_candidates.group_folder(output, "independent_classification")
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
    render_predictions(group, panel)


def render_predictions(group, panel):
    """Reuse out-of-fold predictions only for the same panel and donor folds."""
    from plot_GSE63409_parts_C_D import main as plot

    plan = json.loads((group / "frozen_analysis_plan.json").read_text())
    if plan["features"] != panel.CpG_ID.tolist() or plan["training"] != "GSE63409":
        raise ValueError("The archived GSE63409 classifier panel does not match the screen")
    cv = group / "cross_validation"
    predictions = pd.read_table(cv / "out_of_fold_predictions.tsv")
    folds = pd.read_table(cv / "fold_assignments.tsv").set_index("sample_id", verify_integrity=True)
    if (len(folds) != 74 or folds.donor.nunique() != 20 or set(folds.series) != {"GSE63409"}
            or set(folds.fold) != set(range(1, 6)) or set(predictions.model) != set(geo.MODELS)):
        raise ValueError("Incomplete GSE63409 cross-validation")
    columns = ["series", "donor", "label", "fold"]
    for _, rows in predictions.groupby("model"):
        observed = rows.set_index("sample_id", verify_integrity=True)[columns]
        pd.testing.assert_frame_equal(observed.sort_index(), folds[columns].sort_index())
    plot(group)
    fig = plots.discrimination(predictions, "GSE63409", len(panel), "Five-fold donor-grouped CV · 74 specimens from 20 donors")
    plots.publication.save_publication(fig, group, "GSE63409_CV_ROC_PR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config, = downstream_configs(args.folder.resolve() / "config.yaml")
    run(config, args.offline)
