#!/usr/bin/env python3
"""Compare model-predicted CpGs' AML-minus-healthy effects across two cohorts."""
import argparse
import sys
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from replication_metrics import (external_inference, annotate_candidates, agreement_metrics,
                                 sensitivity_table, validation_plots, sensitivity_plot)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from pipeline_support.artifact_layout import artifact_file
DEFAULT_DATA = ROOT / 'data_corr_0.33_knn_n_3000_n_neg_10000'
EXTERNAL_DELTA = 'Delta_beta_AML_minus_healthy'
EXTERNAL_STATS = ['Healthy_GSE124413_mean_beta', 'Healthy_GSE124413_SD', 'Healthy_GSE124413_n',
                  'AML_GSE124413_mean_beta', 'AML_GSE124413_SD', 'AML_GSE124413_n', EXTERNAL_DELTA]
GROUPS = [('likely_positive', 'Predicted likely positive', 'pred_likely_pos_aml_PNA.csv', '#dd8452'),
          ('negative', 'Predicted negative', 'pred_negatives_PNA.csv', '#4c72b0')]


# Match plot_aggregations.py: talk context, deep blue/orange, 24/16/14 pt text.
TITLE_FONT = 24
AXIS_FONT = 16
ANNOTATION_FONT = 14
PLOT_DPI = 300


def set_plot_style():
    sns.set_theme(style='whitegrid', context='talk', font='DejaVu Sans', rc={
        'axes.titlesize': TITLE_FONT, 'axes.titlepad': 12,
        'axes.labelsize': AXIS_FONT, 'xtick.labelsize': AXIS_FONT,
        'ytick.labelsize': AXIS_FONT, 'legend.fontsize': ANNOTATION_FONT,
        'figure.titlesize': TITLE_FONT, 'axes.spines.top': False,
        'axes.spines.right': False, 'grid.linestyle': '--',
        'grid.linewidth': 0.7, 'grid.alpha': 0.6,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read_predictions(path, group):
    frame = pd.read_csv(path, sep='\t')
    if 'test_gene_names' not in frame or frame['test_gene_names'].duplicated().any():
        raise ValueError(f'{path}: require unique test_gene_names')
    if frame.empty:
        print(f'{group}: no predicted nodes in {path}', flush=True)
        for key in ('Predicted_gene', 'CpG_ID', 'prediction_group'):
            frame.insert(0, key, pd.Series(dtype=object))
        return frame
    names = frame['test_gene_names'].str.split('_', n=1, expand=True)
    if names.shape[1] != 2 or not names[0].str.fullmatch(r'cg\d+').all() or names[1].isna().any():
        raise ValueError(f'{path}: invalid CpG-gene identifiers')
    frame.insert(0, 'prediction_group', group)
    frame.insert(1, 'CpG_ID', names[0])
    frame.insert(2, 'Predicted_gene', names[1])
    return frame


def collapse_external(frame):
    """One beta statistic per CpG; preserve the full gene annotation separately."""
    if frame[['CpG_ID', 'Gene']].duplicated().any():
        raise ValueError('External comparison contains duplicate CpG-gene pairs')
    unique = frame.groupby('CpG_ID', sort=False)[EXTERNAL_STATS].nunique(dropna=False)
    if unique.gt(1).any().any():
        raise ValueError('Different external beta statistics for gene mappings of the same CpG')
    genes = frame.groupby('CpG_ID')['Gene'].agg(lambda values: ';'.join(sorted(set(values.dropna()))))
    result = frame.drop_duplicates('CpG_ID')[['CpG_ID'] + EXTERNAL_STATS].copy()
    result['External_genes'] = result['CpG_ID'].map(genes)
    return result


def internal_statistics(predictions, signal_path, metadata_path, annotated_path):
    """Use exported beta signals, checking their original sample order explicitly."""
    metadata = pd.read_csv(metadata_path, sep='\t')
    sample_ids = pd.read_csv(annotated_path, sep='\t', nrows=0).columns[1:].tolist()
    if metadata['sample_id'].tolist() != sample_ids or metadata['sample_id'].duplicated().any():
        raise ValueError('Metadata sample order differs from original annotated matrix')
    features = sorted({name for frame in predictions for name in frame.test_gene_names})
    signals = (pd.read_csv(signal_path, sep='\t', usecols=features) if features
               else pd.DataFrame(index=metadata.index))
    if len(signals) != len(metadata):
        raise ValueError('Exported signal rows differ from metadata sample count')
    if not np.isfinite(signals.to_numpy()).all() or not signals.ge(0).all().all() or not signals.le(1).all().all():
        raise ValueError('Internal signals must be finite beta values between zero and one')
    healthy = metadata['group'].eq('healthy_control').to_numpy()
    aml = metadata['group'].eq('AML').to_numpy()
    if not healthy.any() or not aml.any() or not np.all(healthy | aml):
        raise ValueError('Expected healthy_control and AML sample groups')
    # Confirm each CpG's multiple gene mappings refer to identical beta signals.
    by_probe = {}
    for feature in features:
        probe = feature.split('_', 1)[0]
        if probe in by_probe and not np.array_equal(signals[feature], signals[by_probe[probe]]):
            raise ValueError(f'Conflicting internal beta values for {probe}')
        by_probe.setdefault(probe, feature)
    output = pd.DataFrame({'CpG_ID': list(by_probe), 'Internal_feature_used': list(by_probe.values())}, dtype=object)
    columns = output['Internal_feature_used'].tolist()
    output['Internal_healthy_mean_beta'] = signals.loc[healthy, columns].mean().to_numpy()
    output['Internal_AML_mean_beta'] = signals.loc[aml, columns].mean().to_numpy()
    output['Internal_delta_beta_AML_minus_healthy'] = output['Internal_AML_mean_beta'] - output['Internal_healthy_mean_beta']
    output['Internal_healthy_n'] = int(healthy.sum())
    output['Internal_AML_n'] = int(aml.sum())
    return output


def match_predictions(frame, external, internal):
    merged = frame.merge(internal, on='CpG_ID', how='left', validate='many_to_one')
    merged = merged.merge(external, on='CpG_ID', how='left', validate='many_to_one', indicator=True)
    merged['Matched_external_CpG'] = merged.pop('_merge').eq('both')
    merged['Predicted_gene_in_external_annotation'] = [
        bool(isinstance(genes, str) and gene in genes.split(';'))
        for gene, genes in zip(merged['Predicted_gene'], merged['External_genes'])]
    merged['External_minus_internal_delta_beta'] = merged[EXTERNAL_DELTA] - merged['Internal_delta_beta_AML_minus_healthy']
    return merged


def output_path(output, filename, suffix):
    path = Path(filename)
    return output / f'{path.stem}_{suffix}{path.suffix}'


def save_plot(fig, output, name, suffix):
    fig.savefig(output_path(output, f'{name}.png', suffix), dpi=PLOT_DPI, bbox_inches='tight')
    fig.savefig(output_path(output, f'{name}.pdf', suffix), bbox_inches='tight')
    plt.close(fig)


def comparison_tables(predictions, internal, external, output, suffix, *, stats_columns=EXTERNAL_STATS):
    """Match predictions to one externally corrected cohort and export per-run statistics."""
    inference_columns = ['External_p_value','External_FDR','External_CI95_low','External_CI95_high','External_testable']
    matched, plot_data, summary = {}, {}, []
    for (group, label, filename, color), frame in zip(GROUPS, predictions):
        joined = annotate_candidates(match_predictions(frame, external, internal))
        joined.to_csv(output_path(output, f'{group}_all_predictions.tsv', suffix), sep='\t', index=False)
        common = joined.loc[joined['Matched_external_CpG']].copy()
        common.to_csv(output_path(output, f'{group}_common_cpg_gene_matches.tsv', suffix), sep='\t', index=False)
        unique = common.drop_duplicates('CpG_ID').copy()
        genes = common.groupby('CpG_ID')['Predicted_gene'].agg(lambda values: ';'.join(sorted(set(values))))
        unique['Predicted_genes'] = unique['CpG_ID'].map(genes)
        # Per-CpG tables should not retain one arbitrary gene's prediction score.
        columns = ['prediction_group', 'CpG_ID', 'Predicted_genes', 'External_genes',
                   'Internal_healthy_mean_beta', 'Internal_AML_mean_beta',
                   'Internal_delta_beta_AML_minus_healthy', 'Internal_healthy_n', 'Internal_AML_n'] + stats_columns + ['External_minus_internal_delta_beta'] + inference_columns + ['Direction_concordant', 'Internal_absolute_delta_beta', 'External_absolute_delta_beta', 'Absolute_delta_error', 'External_significant', 'Meets_exploratory_criterion']
        unique = unique[columns].sort_values('CpG_ID')
        unique.to_csv(output_path(output, f'{group}_common_unique_cpgs.tsv', suffix), sep='\t', index=False)
        finite = np.isfinite(unique[['Internal_delta_beta_AML_minus_healthy', EXTERNAL_DELTA]].to_numpy()).all(axis=1)
        valid = unique.loc[finite].copy()
        if valid.empty:
            # Counts are observed zeros. Effects, correlations and rates have no denominator.
            summary.append(dict(prediction_group=group, predicted_features=len(frame),
                predicted_unique_cpgs=frame.CpG_ID.nunique(), common_features=len(common),
                common_unique_cpgs=len(unique), plotted_unique_cpgs=0,
                excluded_missing_delta=int((~finite).sum()), external_testable_cpgs=0,
                exploratory_criterion_count=0, exploratory_criterion_fraction=np.nan,
                common_cpg_fraction=len(unique)/frame.CpG_ID.nunique() if len(frame) else np.nan))
            matched[group], plot_data[group] = unique, valid
            continue
        x = valid['Internal_delta_beta_AML_minus_healthy'].to_numpy()
        y = valid[EXTERNAL_DELTA].to_numpy()
        varied = len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
        row = dict(prediction_group=group, predicted_features=len(frame), predicted_unique_cpgs=frame['CpG_ID'].nunique(),
                   common_features=len(common), common_unique_cpgs=len(unique), plotted_unique_cpgs=len(valid),
                   excluded_missing_delta=int((~finite).sum()),
                   internal_mean_delta_beta=float(x.mean()), external_mean_delta_beta=float(y.mean()),
                   mean_external_minus_internal_delta_beta=float((y-x).mean()),
                   median_external_minus_internal_delta_beta=float(np.median(y-x)),
                   internal_median_absolute_delta_beta=float(np.median(np.abs(x))),
                   external_median_absolute_delta_beta=float(np.median(np.abs(y))),
                   same_direction_fraction=float(np.mean(np.sign(x) == np.sign(y))),
                   pearson_r=float(pearsonr(x,y).statistic) if varied else None,
                   spearman_r=float(spearmanr(x,y).statistic) if varied else None)
        row['common_cpg_fraction']=len(unique)/frame['CpG_ID'].nunique() if len(frame) else 0.0
        row.update(agreement_metrics(valid))
        summary.append(row)
        matched[group], plot_data[group] = unique, valid
    pd.DataFrame(summary).to_csv(output_path(output, 'summary.tsv', suffix), sep='\t', index=False)
    overlap = sorted(set(matched['negative']['CpG_ID']) & set(matched['likely_positive']['CpG_ID']))
    pd.DataFrame({'CpG_ID': overlap}).to_csv(output_path(output, 'cpgs_in_both_prediction_groups.tsv', suffix), sep='\t', index=False)
    set_plot_style()
    sensitivity = sensitivity_table(plot_data)
    sensitivity.to_csv(output_path(output, 'criterion_sensitivity.tsv', suffix), sep='\t', index=False)
    return matched, plot_data, summary, sensitivity, overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--config',type=Path,default=ROOT/'config/config.yaml')
    parser.add_argument('--external',type=Path,default=HERE/'results/cpg_gene_beta_comparison.tsv')
    parser.add_argument('--external-universe',type=Path,help='Full shared CpG table for BH correction')
    parser.add_argument('--metadata',type=Path)
    parser.add_argument('--matrix','--annotated-matrix',dest='annotated_matrix',type=Path)
    parser.add_argument('--generated-dir',type=Path)
    parser.add_argument('--model',choices=['PNA','GCN','GraphSAGE','GATv2','GraphTransformer','TabPFN','TabICL','XGBoost','CatBoost'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--tables-only', action='store_true', help='Export comparison tables without rendering per-run plots')
    args=parser.parse_args()
    if args.data is None or args.metadata is None or args.annotated_matrix is None:
        from pipeline_support.dataset_configs import downstream_configs
        from train_gnn.model_settings import apply_model_settings
        path=args.data/'config.yaml' if args.data is not None and (args.data/'config.yaml').is_file() else args.config
        configs=downstream_configs(path)
        if len(configs)!=1:parser.error('Select one dataset config, or use external_evaluation/run_comparisons.py for multiple datasets')
        selected=configs[0]
        if args.model is None:args.model=str(selected.best_trained_model)
        current=apply_model_settings(selected,args.model)
        def absolute(value):
            value=Path(value)
            return (value if value.is_absolute() else ROOT/'train_gnn'/value).resolve()
        if args.data is None:args.data=absolute(current.p_base)
        if args.metadata is None:args.metadata=absolute(current.p_sample_metadata)
        if args.annotated_matrix is None:args.annotated_matrix=absolute(current.p_arrays)
        if args.generated_dir is None:args.generated_dir=absolute(current.p_generated_files)
    args.model=args.model or 'PNA'
    args.data=args.data.resolve()
    global GROUPS
    GROUPS=[(group,label,filename.replace('PNA',args.model),color) for group,label,filename,color in GROUPS]
    suffix=args.model+'_'+args.data.name.removeprefix('data_')
    output=args.output.resolve() if args.output else args.data/'evaluation'
    output.mkdir(parents=True,exist_ok=True)
    signal_path=args.data/'preprocessed/combined_pos_neg_signals_aml.csv'
    generated=args.generated_dir.resolve() if args.generated_dir else args.data/'generated'
    inputs=[args.external,args.metadata,args.annotated_matrix,signal_path]
    from extract_predictions import comparison_groups
    extracted=output/('extracted_'+suffix)
    _,group_sources=comparison_groups(args.data,args.model,extracted,generated_dir=generated)
    inputs.extend(group_sources)
    for prefix in ['test_ids','true_labels','pred_labels','best_class_pred_probs']:
        inputs.append(artifact_file(generated,f'{prefix}_aml_{args.model}.pt'))
    inputs.append(artifact_file(generated,f'test_probe_genes_aml_{args.model}.csv'))
    predictions=[]
    for group,label,filename,color in GROUPS:
        path=extracted/filename
        frame=read_predictions(path,group)
        if group == 'negative':
            # Older archives may export classes 3–5; compare predicted class 5 only.
            frame = frame.loc[frame['pred_labels'].eq(5)].copy()
        frame.to_csv(output_path(output,f'{group}_extracted_cpg_genes.tsv',suffix),sep='\t',index=False)
        predictions.append(frame);inputs.append(path)
    internal = internal_statistics(predictions, signal_path, args.metadata, args.annotated_matrix)
    external_pairs = pd.read_csv(args.external, sep='\t', dtype={'CpG_ID': str, 'Gene': str})
    # Restrict annotation work only. BH correction still uses the entire shared array.
    if args.tables_only:
        probes = {site for prediction in predictions for site in prediction.CpG_ID}
        external_pairs = external_pairs.loc[external_pairs.CpG_ID.isin(probes)]
    external = collapse_external(external_pairs)
    universe_path = args.external_universe or args.external.parent / 'shared_cpg_statistics.tsv'
    if not universe_path.is_file():
        raise FileNotFoundError(f'{universe_path}: full shared-CpG universe required for FDR; run external_evaluation/evaluate_datasets.py')
    universe = pd.read_csv(universe_path, sep='\t', dtype={'CpG_ID': str})
    inferred = external_inference(universe)
    inputs.append(universe_path)
    inference_columns = ['External_p_value','External_FDR','External_CI95_low','External_CI95_high','External_testable']
    # Ensure the inferential universe describes the exact effect table being plotted.
    check = external.merge(universe[['CpG_ID'] + EXTERNAL_STATS], on='CpG_ID', how='left',
                           validate='one_to_one', suffixes=('_plot','_universe'), indicator=True)
    if not check['_merge'].eq('both').all():
        raise ValueError('External comparison CpGs absent from FDR universe')
    for field in EXTERNAL_STATS:
        if not np.allclose(check[field+'_plot'], check[field+'_universe'], equal_nan=True, atol=1e-10):
            raise ValueError(f'External comparison differs from FDR universe: {field}')
    external = external.merge(inferred[['CpG_ID'] + inference_columns], on='CpG_ID', validate='one_to_one')
    target = output_path(output, 'external_differential_methylation_universe.tsv', suffix)
    if target.is_symlink():
        target.unlink()
    inferred[['CpG_ID', EXTERNAL_DELTA] + inference_columns].to_csv(target, sep='\t', index=False)
    matched, plot_data, summary, sensitivity, overlap = comparison_tables(predictions, internal, external, output, suffix)
    if any(frame.empty for frame in plot_data.values()):
        print(f'{args.model}: empty comparison group, saved tables and skipped paired plots', flush=True)
        return
    if args.tables_only:
        print(f'{args.model}: comparison tables ready in {output}', flush=True)
        return
    save_plot(validation_plots(plot_data,summary,GROUPS,'Original cohort'), output, 'delta_beta_original_vs_external', suffix)
    save_plot(sensitivity_plot(sensitivity,GROUPS), output, 'criterion_sensitivity', suffix)
    rng = np.random.default_rng(32)
    fig, axes = plt.subplots(1,2,figsize=(17,6.5),constrained_layout=True)
    for ax,column,title in [(axes[0],'External_minus_internal_delta_beta','Change in effect between cohorts'),
                            (axes[1],EXTERNAL_DELTA,'Absolute external methylation effect')]:
        for position,(group,label,filename,color) in enumerate(GROUPS,1):
            values=plot_data[group][column].to_numpy()
            if column==EXTERNAL_DELTA:
                values=np.abs(values)
            box=ax.boxplot([values],positions=[position],widths=.5,showfliers=False,patch_artist=True,
                           medianprops={'color':'black','linewidth':1.8},
                           whiskerprops={'color':color,'linewidth':1.4},capprops={'color':color,'linewidth':1.4})
            box['boxes'][0].set(facecolor=color,edgecolor=color,linewidth=1.5,alpha=.3)
            ax.scatter(position+rng.uniform(-.15,.15,len(values)),values,color=color,alpha=.35,s=14,edgecolors='none',rasterized=True)
        ax.axhline(0,color='#999999',lw=.8)
        ax.set(xticks=[1,2],xticklabels=[label.replace('Predicted ', 'Predicted\n') for _,label,_,_ in GROUPS],title=title,
               ylabel='External Δβ − original Δβ' if column!='Delta_beta_AML_minus_healthy' else '|External Δβ|')
    save_plot(fig,output,'delta_beta_shift_by_prediction_group',suffix)
    report=dict(external_inference={'method':'Two-sided Welch t-test from sample mean, sample SD (ddof=1), per-CpG n',
                'FDR_method':'Benjamini-Hochberg before candidate selection; untestable sites retained as p=1 in family',
                'FDR_universe':str(universe_path.resolve()), 'FDR_family_size':len(universe),
                'testable_CpGs':int(inferred.External_testable.sum()), 'CI':'95% pointwise Welch interval; no covariate or batch adjustment',
                'criterion':'abs(external delta)>=0.20 AND P<0.01 AND BH FDR<0.01 AND consistent nonzero direction',
                'threshold_status':'Exploratory defaults selected for this analysis; not prospectively registered',
                'sensitivity':'effect thresholds 0.05,0.10,0.20; FDR cutoffs 0.01,0.05,0.10',
                'method_reference':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind_from_stats.html'},
                prediction_group_source='exported_csv' if group_sources else 'reconstructed_from_tensors',
                prediction_group_source_files=[str(path.resolve()) for path in group_sources], model=args.model, model_artifact_directory=str(generated), data_directory=str(args.data), output_suffix=suffix, delta_definition='mean beta in AML minus mean beta in healthy controls',
                delta_shift_definition='external delta beta minus original delta beta',
                original_samples={'healthy':int(internal['Internal_healthy_n'].iloc[0]),'AML':int(internal['Internal_AML_n'].iloc[0])},
                external_cohorts={'healthy':'GSE124413','AML':'GSE124413'},
                plot_style={'reference':'train_gnn/plot_aggregations.py','theme':'whitegrid','context':'talk',
                            'title_font':TITLE_FONT,'axis_tick_font':AXIS_FONT,'annotation_font':ANNOTATION_FONT,
                            'negative_color':'#4c72b0','likely_positive_color':'#dd8452','png_dpi':PLOT_DPI},
                match_key='CpG_ID only; gene annotations retained separately',
                plotting_unit='unique CpG within each prediction group; no duplicated points for multiple genes',
                cpgs_in_both_prediction_groups=len(overlap),groups=summary,
                input_sha256={str(path.resolve()):digest(path) for path in inputs},
                sample_order_check='Exported signals aligned to metadata after verifying original annotated matrix sample-ID header',
                limitations='Exploratory GSE124413 comparison of pretreatment childhood AML and healthy donor marrow. No adjustment for batch, age, sex or cell composition. Welch p-values, BH FDR and pointwise confidence intervals do not remove confounding or establish independent replication. Predicted classes depend on graph/methylation selection and are not external ground truth. Thresholds are exploratory, not prospectively registered.')
    output_path(output, 'analysis_report.json', suffix).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    lines=[f'# {args.model} prediction groups versus GSE124413','',
           'Δβ = mean(AML beta) − mean(healthy beta). ΔΔβ = external Δβ − original Δβ.',
           f"Original cohort: {report['original_samples']['healthy']} healthy controls and {report['original_samples']['AML']} AML samples. External cohort: GSE124413 healthy donor marrow and pretreatment childhood AML.",
           'CpGs are matched by exact CpG_ID. Multiple gene mappings count once per CpG in plots and summary statistics.','',
           '| Prediction group | Input CpG-gene rows | Input unique CpGs | Common unique CpGs | Pearson r | Median absolute external Δβ |',
           '|---|---:|---:|---:|---:|---:|']
    for (group,label,filename,color),row in zip(GROUPS,summary):
        r=f"{row['pearson_r']:.4f}" if row['pearson_r'] is not None else 'undefined'
        lines.append(f"| {label} | {row['predicted_features']} | {row['predicted_unique_cpgs']} | {row['common_unique_cpgs']} | {r} | {row['external_median_absolute_delta_beta']:.4f} |")
    lines += ['', '### Complementary reproducibility metrics', '',
              '| Group | Spearman | Direction agreement | MAE | Median original / external absolute Δβ | External absolute Δβ > 0.10 / > 0.20 | FDR < 0.01 | Exploratory criterion |',
              '|---|---:|---:|---:|---|---|---:|---:|']
    for row in summary:
        spearman = f"{row['spearman_r']:.3f}" if row['spearman_r'] is not None else 'undefined'
        lines.append(f"| {row['prediction_group']} | {spearman} | {row['same_direction_fraction']:.1%} | {row['mean_absolute_error']:.4f} | {row['internal_median_absolute_delta_beta']:.4f} / {row['external_median_absolute_delta_beta']:.4f} | {row['external_absolute_delta_gt_0.10_fraction']:.1%} / {row['external_absolute_delta_gt_0.20_fraction']:.1%} | {row['external_significant_fraction']:.1%} | {row['exploratory_criterion_count']}/{row['plotted_unique_cpgs']} ({row['exploratory_criterion_fraction']:.1%}) |")
    lines += ['', 'Exploratory support requires |external delta| >= 0.20, P < 0.01, BH FDR < 0.01, and consistent nonzero direction. Rates use finite externally matched unique CpGs, not all exported CpG-gene rows. BH uses all shared unique CpGs before candidate selection; untestable sites retain a family slot as p=1 and receive missing inference. Confidence intervals are unadjusted pointwise Welch intervals.',
              'Sensitivity thresholds: absolute external effects 0.05/0.10/0.20 and FDR 0.01/0.05/0.10. Direction concordance includes exact zero-zero sign agreement; support requires nonzero effects. Effect-size summaries use strict >0.10 and >0.20.',
              'Additional outputs: criterion_sensitivity PNG/PDF/TSV and external_differential_methylation_universe TSV. Per-CpG exports include external p-values, FDR, 95% CI and support flags.',
              '',f'Common CpGs assigned to both prediction groups: {len(overlap)}. Such CpGs remain in both group panels; the groups are not assumed independent.',
              '', f'Plots: `delta_beta_original_vs_external_{suffix}.png` and `delta_beta_shift_by_prediction_group_{suffix}.png`, with PDF versions.',
              'Tables retain all extracted features, all matching CpG-gene rows, unique matched CpGs, and unmatched predictions (Matched_external_CpG=false).',
              '',report['limitations'],'',
              f'Regenerate from aml_analysis with `python external_evaluation/compare_pna_predictions.py --data {args.data}`.']
    output_path(output, 'README.md', suffix).write_text('\n'.join(lines)+'\n')
    print(json.dumps({'output':str(output),'suffix':suffix,'groups':summary,'cpgs_in_both_prediction_groups':len(overlap)},indent=2))


if __name__=='__main__':
    main()
