"""Five-run AML candidate reports under the dataset's generated directory."""
from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
import pandas as pd

from post_evaluation_support import analysis, classifiers
from post_evaluation_support.cross_cohort_pipeline import aml_expression_figures
from post_evaluation_support.expression_resources import download
from post_evaluation_support.plot_models_metrics_mean_std import render
from post_evaluation_support.selected_candidates import (
    classify, consensus, distribution, genomic_context, group_folder,
)

ROOT = Path(__file__).resolve().parents[1]


def evaluation_runs(output, models):
    """Allow a full set of archived evaluation tables when training files are absent."""
    runs = sorted((p for p in (output/'evaluation').glob('run*')
                   if p.is_dir() and p.name[3:].isdigit()), key=lambda p: int(p.name[3:]))
    suffix = 'PNA_' + output.parent.name.removeprefix('data_')
    required = ('summary','criterion_sensitivity','likely_positive_common_unique_cpgs',
                'negative_common_unique_cpgs','likely_positive_all_predictions')
    if len(runs) != 5 or 'PNA' not in models or not all(
            (run/f'{stem}_{suffix}.tsv').is_file() for run in runs for stem in required):
        raise FileNotFoundError(f'{output}: no completed training archives or complete five-run PNA evaluation')
    return runs


def expression(output, cache, features, matrices, args):
    work = cache/'expression'
    data = work/'data'
    data.mkdir(parents=True, exist_ok=True)
    original, ometa, external, emeta = matrices
    original[features].to_csv(data/'original_candidate_beta.tsv.gz', sep='\t')
    ometa.to_csv(data/'original_patient_annotations.tsv', sep='\t')
    panel = pd.DataFrame({'CpG_ID':features})
    for x, meta, column in [(original, ometa, 'Internal_delta_beta_AML_minus_healthy'),
                            (external, emeta, 'Delta_beta_AML_minus_healthy')]:
        beta = x.loc[meta.index, features]
        panel[column] = (beta[meta.label == 1].mean()-beta[meta.label == 0].mean()).to_numpy()
    panel.to_csv(data/'fixed_candidate_panel.tsv', sep='\t', index=False)
    ann = panel[['CpG_ID']]
    for path in (ROOT/'raw/GPL13534_probe_annotation.tsv',
                 Path(analysis.__file__).parent/'resources/GPL13534_context.tsv.gz'):
        info = pd.read_csv(path, sep='\t',dtype=str).rename(columns={'ID':'CpG_ID'})
        ann = ann.merge(info.loc[info.CpG_ID.isin(features)], on='CpG_ID', validate='one_to_one')
    if len(ann) != len(features):
        raise ValueError('Missing AML genomic annotations')
    ann.to_csv(data/'candidate_genomic_annotation.tsv', sep='\t', index=False)
    part = Path('methylation_expression/cross_cohort_comparison')
    result = work/part
    source = result/'source'
    source.mkdir(parents=True,exist_ok=True)
    for name in ['GSE15061_series_matrix.txt.gz','GPL570_probe_annotation.tsv','HGNC_complete_set.tsv']:
        prior = output/'post_evaluation'/part/'source'/name
        if prior.is_file() and not (source/name).exists():
            shutil.copyfile(prior,source/name)
    aml_expression_figures(work,args.rscript,args.offline,args.refresh_expression)
    group = group_folder(output,'external_gene_expression_comparision')
    filename = f'all_{len(features)}_cross_cohort_CpGs.tsv'
    table = pd.read_csv(result/'data'/filename,sep='\t')
    points = table.dropna(subset=['expression_log2FC'])
    points.to_csv(group/'data/plotted_cpgs.tsv',sep='\t',index=False)
    for name in [filename,'all_CpG_gene_expression_results.tsv','selected_gene_expression_results.tsv',
                 'summary_statistics.tsv','inverse_direction_gene_pairs.tsv','displayed_CpG_gene_labels.tsv',
                 'plotted_genomic_context.tsv','label_positions.tsv','GSE15061_sample_metadata.tsv']:
        shutil.copyfile(result/'data'/name, group/'data'/name)
    for path in [data/'fixed_candidate_panel.tsv', data/'candidate_genomic_annotation.tsv',
                 result/'manifest.json',result/'validation.json',result/'REPORT.md']:
        shutil.copyfile(path,group/'data'/path.name)
    for path in (result/'plots').glob(f'AML_{len(features)}_CpGs_methylation_vs_GSE15061_expression.*'):
        shutil.copyfile(path,group/'plots'/path.name)
    print(f'GSE15061: {len(points)} of {len(features)} prioritised CpGs pass both expression filters')
    genomic_context(work, group_folder(output,'aml_genomic_context'), features, 'AML')


    # Keep earlier panel-specific exports out of the active report after a new selection.
    for folder, pattern in [(group/'data', 'all_*_cross_cohort_CpGs.tsv'),
                            (group/'plots', 'AML_*_CpGs_methylation_vs_GSE15061_expression.*'),
                            (output/'aml_genomic_context/data', 'AML_*_CpG_genomic_context.*')]:
        for old in folder.glob(pattern):
            count = old.name.split('_')[1]
            if count.isdigit() and int(count) != len(features):
                saved = cache/'previous_panels'/folder.relative_to(output)
                saved.mkdir(parents=True, exist_ok=True)
                old.replace(saved/old.name)


def independent(output, cache, features, settings, offline):
    from post_evaluation_support.candidate_comparison import render_independent_cv
    from external_evaluation.evaluate_independent_GSE63409 import evaluate
    from external_evaluation.plot_GSE63409_parts_C_D import main as plot
    source = output/'historical_independent_classification_gse63409/source/GSE63409_series_matrix.txt.gz'
    download('https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63409/matrix/'+source.name,source,offline)
    group = group_folder(output,'independent_classification_gse63409')
    # A fresh workspace prevents reusing predictions from a different panel or model.
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        (work/'source').mkdir()
        (work/'source'/source.name).symlink_to(source)
        evaluate(cache,work,features,dict(models=classifiers.PARAMETERS,foundation_models=settings))
        plot(work)
        for part in ('data','plots'):
            shutil.copytree(work/part,group/part,dirs_exist_ok=True)
        for path in [*work.glob('*.json'),*work.glob('*.tsv'),work/'cross_validation/fold_assignments.tsv',
                     work/'cross_validation/out_of_fold_predictions.tsv']:
            shutil.copyfile(path,group/'data'/path.name)
    render_independent_cv(group, 'GSE63409', 'AML', len(features))


def training_summary(dataset, runs, models):
    from pipeline_support.training_runs import archived_training_outputs

    if len(runs) >= 2 and all(set(models) <= set(json.loads((r/'run.json').read_text())['models']) for r in runs):
        import matplotlib.pyplot as plt
        with plt.rc_context({'axes.grid': False}):
            render(ROOT.name, 'AML', base=dataset, runs=runs, models=models, find_outputs=archived_training_outputs)
        print(f'AML heatmap rebuilt from {[r.name for r in runs]}', flush=True)


def create_groups(config, runs, models, args):
    dataset = Path(config.p_base).resolve()
    output = dataset/'generated'
    if 'PNA' not in models:
        return
    selected = consensus(output,dataset,runs,'AML')
    from external_evaluation import replication_metrics
    from pipeline_support.seed_inputs import DELTA_COLUMN, validate_seed_manifest
    from post_evaluation_support.seed_consensus_delta_beta import render as render_seed_comparison

    validate_seed_manifest(config)
    render_seed_comparison(config, runs, selected, replication_metrics,
                           disease='AML', seed_id='CpG_ID', seed_delta=DELTA_COLUMN,
                           seed_split='test')
    features = selected.CpG_ID.tolist()
    cache = output/'.accumulate_cache'
    cache.mkdir(exist_ok=True)
    matrices = analysis.get_matrices(ROOT,config,set(features),cache)
    original, ometa, external, emeta = matrices
    beta = original.loc[ometa.index,features]
    delta = beta[ometa.label==1].mean()-beta[ometa.label==0].mean()
    np.testing.assert_allclose(delta,selected.Internal_delta_beta,atol=1e-8,rtol=0)
    distribution(group_folder(output,'external_delta_beta'),selected,external,emeta,'AML')
    settings = classify(group_folder(output,'external_classification'),config,cache,matrices,features,
                        root=ROOT,disease='AML')
    expression(output,cache,features,matrices,args)
    independent(output,cache,features,settings,args.offline)
