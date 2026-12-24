"""Evaluate the primary childhood AML EPIC cohort."""
import argparse
from pathlib import Path
import pandas as pd
import aml_validation_plots as plots
from replication_metrics import EXTERNAL, INTERNAL, annotate_candidates
from pipeline_support.dataset_configs import downstream_configs
from pipeline_support.seed_inputs import validate_seed_manifest
from post_evaluation_support import analysis
from gse124413 import SERIES, RESULTS, BASE, ensure_reference, read_beta

def evaluate(config, generated, ranked, beta, meta, stats, accession):
    panel = ranked.loc[ranked.group.eq(plots.GROUPS[-1]) & ranked.n_runs.eq(5)].merge(
        stats, on="CpG_ID", validate="one_to_one"
    )
    panel = annotate_candidates(
        panel, plots.support_threshold(accession), p_value_threshold=0.01, fdr_threshold=0.01
    )
    panel = (
        panel.loc[panel.Meets_exploratory_criterion]
        .sort_values(EXTERNAL, key=lambda s: s.abs(), ascending=False)
        .copy()
    )
    print(
        f"{len(stats)} CpGs screened, {len(panel)} selected, {beta[panel.CpG_ID].isna().sum().sum()} missing values",
        flush=True,
    )
    panel.to_csv(generated / "consensus_delta_beta/data/screen.tsv", sep="\t", index=False)

    panel["External_delta_beta"] = panel[EXTERNAL]
    panel["Internal_delta_beta"] = panel[INTERNAL]
    features = panel.CpG_ID.tolist()
    original = analysis.read_original(config.p_arrays, set(features))[features]
    ometa = analysis.original_metadata(config, original)
    external = beta[features]
    plots.render_validation(
        config, panel, external, meta, generated=generated, reference=stats, accession=accession
    )
    plots.panel_plots(original, ometa, external, meta, panel.copy(), generated / "external_delta_beta", accession)



def run(config,offline=False):
    validate_seed_manifest(config)
    ensure_reference(offline=offline)
    generated=Path(config.p_base).resolve()/'generated'
    (generated/'consensus_delta_beta/data').mkdir(parents=True,exist_ok=True)
    (generated/'reports').mkdir(exist_ok=True)
    ranked=plots.rankings(config)
    wanted=set(ranked.CpG_ID)
    beta,meta=read_beta(BASE/'raw',wanted)
    stats=pd.read_table(RESULTS/'shared_cpg_statistics.tsv')
    stats=stats.loc[stats.CpG_ID.isin(wanted)].drop(columns=['Genes','annotation_status'])
    stats.to_csv(generated/'consensus_delta_beta/data/ranked_epic_statistics.tsv',sep='\t',index=False)
    beta.to_csv(generated/'consensus_delta_beta/data/ranked_epic_beta.tsv.gz',sep='\t')
    evaluate(config,generated,ranked,beta,meta,stats,SERIES)
    from plot_measurable_top_k import render
    from epic_report import validation_bundle
    render(generated/'consensus_delta_beta')
    validation_bundle(generated)
    return generated

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    config,=downstream_configs(args.folder.resolve()/'config.yaml')
    run(config,args.offline)

if __name__=='__main__':main()
