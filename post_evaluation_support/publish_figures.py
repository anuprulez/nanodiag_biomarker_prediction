#!/usr/bin/env python3
"""Export source tables for the standalone GraphMeXplain publication figures."""
import json
import os
from dataclasses import dataclass
from pathlib import Path
import math
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = {
    'aml_analysis': 'data_corr_0.2_knn_n_3000_n_neg_10000',
    'breast_cancer_analysis': 'data_corr_0.33_knn_n_3000_n_neg_10000',
}
FIGURES_DIR = ROOT/'publicaton_figures'
MACRO = 'validation_test_macro_f1_by_preprocessing'
MACRO_GROUP = 'model_macro_f1_by_preprocessing'
MODELS = ('PNA', 'GCN', 'GraphSAGE', 'GATv2', 'GraphTransformer', 'TabPFN', 'TabICL', 'XGBoost')
CONFIGURATIONS = (
    (0.2, 3000, 10000), (0.33, 3000, 10000), (0.5, 3000, 10000), (0.7, 3000, 10000),
    (0.33, 500, 10000), (0.33, 1500, 10000), (0.33, 4500, 10000),
    (0.33, 3000, 5000), (0.33, 500, 15000), (0.33, 1500, 15000),
)
CONSENSUS = 'consensus_delta_beta/data'
SEED_COMPARISON = f'{CONSENSUS}/delta_beta_stringent_seeds_and_pna_lp_five_runs.tsv'
FIGURE_FILES = {
    **{f'Figure {number}': f'Figure_{number}.pdf' for number in range(2, 10)},
    **{f'Figure S{number}': f'Supplementary_Figure_{number}.pdf' for number in range(1, 24)},
}


@dataclass
class Table:
    title: str
    frame: pd.DataFrame
    source: str


@dataclass
class Figure:
    number: str
    title: str
    tables: list[Table]
    note: str = ''


def relative(path):
    return Path(os.path.relpath(path, ROOT)).as_posix()


def relative_provenance(value):
    # Saved run tables can come from another checkout.
    def convert(entry):
        path, separator, message = entry.partition(': ')
        if not Path(path).is_absolute():
            return entry
        for disease in ('breast_cancer_analysis', 'aml_analysis'):
            marker = f'/{disease}/'
            if marker in path:
                return disease + '/' + path.rsplit(marker, 1)[1] + separator + message
        return relative(path) + separator + message

    return ';'.join(convert(entry) for entry in value.split(';'))


def load(path):
    return pd.read_csv(path, sep=',' if path.suffix == '.csv' else '\t')


def source_table(path, title):
    return Table(title, load(path), relative(path))


def validate_pdf_catalog(figures_dir):
    import pymupdf

    expected = set(FIGURE_FILES.values())
    found = {path.name for path in figures_dir.glob('*.pdf')} - {'Figure_1.pdf'}
    if found != expected:
        raise ValueError(f'{figures_dir}: missing PDFs {sorted(expected - found)}, '
                         f'unmapped PDFs {sorted(found - expected)}')
    for name in FIGURE_FILES.values():
        with pymupdf.open(figures_dir/name) as document:
            if len(document) != 1 or not document[0].get_text().strip():
                raise ValueError(f'{name}: expected one figure page with readable labels')


def prepare_macro(dataset):
    generated = dataset/'generated'
    original = generated/'preprocessing_comparison'
    output = generated/MACRO_GROUP
    data = output/'data'
    plots = output/'plots'
    data.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    table_names = [f'{MACRO}.tsv', 'validation_macro_f1_heatmap.tsv', 'test_macro_f1_heatmap.tsv',
                   'macro_f1_sources.json']
    plot_names = [f'{MACRO}.{suffix}' for suffix in ('pdf', 'png', 'svg')]

    def copy_artifacts(source):
        for names, target in ((table_names, data), (plot_names, plots)):
            for name in names:
                shutil.copyfile(source/name, target/name)

    if all((original/name).is_file() for name in [*table_names, *plot_names]):
        copy_artifacts(original)
    else:
        configs = [dataset.parent/f'data_corr_{corr:g}_knn_n_{neighbors}_n_neg_{unknown}'
                   for corr, neighbors, unknown in CONFIGURATIONS]
        script = dataset.parent/'external_evaluation/compare_macro_f1_heatmaps.py'
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            command = [sys.executable, str(script), '--folders', *(str(f) for f in configs),
                       '--models', *MODELS, '--output', temporary]
            published_scores = data/'published_run1_macro_f1.tsv'
            if dataset.parent.name == 'aml_analysis' and published_scores.is_file():
                command += ['--published-scores', str(published_scores)]
            subprocess.run(command, check=True)
            copy_artifacts(Path(temporary))

    long = load(data/f'{MACRO}.tsv')
    columns = ('source_file', 'validation_source_file', 'test_source_file')
    for column in columns:
        long[column] = long[column].fillna('').map(relative_provenance)
    long.to_csv(data/f'{MACRO}.tsv', sep='\t', index=False)
    manifest_path = data/'macro_f1_sources.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['skipped_folders'] = [relative_provenance(folder) for folder in manifest['skipped_folders']]
    for record in manifest['sources']:
        for column in columns:
            if isinstance(record.get(column), str):
                record[column] = relative_provenance(record[column])
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    expected = {(corr, neighbors, unknown, model) for corr, neighbors, unknown in CONFIGURATIONS for model in MODELS}
    actual = set(long[['corr', 'num_neighbours', 'num_unknown', 'model']].itertuples(index=False, name=None))
    if actual != expected or len(long) != len(expected):
        raise ValueError(f'{relative(data)}: expected exactly ten preprocessing configurations and eight models')
    return data


def metric_data(generated, number):
    data = generated/'models_vs_metrics_mean_std/data'
    return Figure(number, 'Model performance across five runs', [
        source_table(data/'metrics_mean_sample_std.tsv', 'Heatmap cells'),
        source_table(data/'metrics_by_run.tsv', 'Per-run values'),
    ])


def methylation_data(generated, number):
    data = generated/'external_delta_beta/data'
    note = ''
    return Figure(number, 'External-cohort candidate methylation distributions', [
        source_table(data/'selected_cpgs.tsv', 'CpG panel, order and effect sizes'),
        source_table(data/'external_beta.tsv.gz', 'Sample-level beta matrix'),
        source_table(data/'external_samples.tsv', 'Sample groups'),
    ], note)


def delta_data(dataset, number, is_bc):
    if __package__:
        from . import panel_threshold
    else:
        sys.path.insert(0, str(ROOT))
        from post_evaluation_support import panel_threshold
    data = dataset/'generated'/CONSENSUS
    suffix = 'PNA_' + dataset.name.removeprefix('data_')
    disease = 'BC' if is_bc else 'AML'
    internal, external = (f'Internal_delta_beta_{disease}_minus_healthy',
                          f'Delta_beta_{disease}_minus_healthy')
    tables = []
    rng = np.random.default_rng(32)
    for position, group in enumerate(('likely_positive', 'negative')):
        path = data/f'{group}_common_unique_cpgs_{suffix}.tsv'
        frame = load(path).dropna(subset=[internal, external])
        frame['within_criterion'] = (frame[external].abs().ge(panel_threshold(disease))
            & frame.External_p_value.lt(.01) & frame.External_FDR.lt(.01)
            & (frame[internal] * frame[external]).gt(0))
        for offset, (cohort, col) in enumerate((('original', internal), ('external', external)), start=1):
            frame[f'{cohort}_absolute_delta_beta'] = frame[col].abs()
            frame[f'{cohort}_boxplot_x'] = 3 * position + offset + rng.uniform(-.13, .13, len(frame))
        tables.append(Table(f'Panels {"A" if position == 0 else "B"} and C — {group}',
                            frame, relative(path)))
    summary = data/f'delta_beta_original_vs_external_abs_external_ge_{panel_threshold(disease):.2f}_summary_{suffix}.tsv'
    tables.append(source_table(summary, 'Panel D — criterion counts and correlations'))
    note = ('The plotted LP/RN denominators are 177/67; caption text reports 189/70.'
            if is_bc else 'The plotted LP/RN denominators are 254/215; caption text reports 259/218.')
    return Figure(number, 'Original versus external cohort Δβ', tables, note)


def graph_tables(pdf, node):
    """Recover the actual plotted node centers and edges from the vector subgraph."""
    import pymupdf

    with pymupdf.open(pdf) as document:
        page = document[0]
        names = {int(key): name for key, name in re.findall(r'\b(\d+)\s*:\s*(cg\d+_\S+)', page.get_text())}
        labels = [(int(w[4]), (0.5 * (w[0] + w[2]), 0.5 * (w[1] + w[3])))
                  for w in page.get_text('words') if w[4].isdigit() and int(w[4]) in names]
        nodes, segments = [], []
        for drawing in page.get_drawings():
            items = drawing['items']
            width = drawing['width']
            if width and abs(width - 1.2) < .001 and len(items) == 1 and items[0][0] == 'l':
                segments.append(items[0][1:])
            fill = drawing['fill']
            if not (fill and max(fill) - min(fill) > .25 and all(item[0] == 'c' for item in items)):
                continue
            rect = drawing['rect']
            center = (0.5 * (rect.x0 + rect.x1), 0.5 * (rect.y0 + rect.y1))
            identifier, label = min(labels, key=lambda match: math.dist(center, match[1]))
            if math.dist(center, label) > 5:
                raise ValueError(f'{relative(pdf)}: could not match the node marker to its label')
            group = 'explained' if identifier == node else 'seed' if fill[1] > .49 else 'other'
            nodes.append((identifier, names[identifier], group, *center))
    if set(names) != {row[0] for row in nodes} or len(names) != len(nodes):
        raise ValueError(f'{relative(pdf)}: vector node markers disagree with the legend')
    edges = []
    for segment in segments:
        endpoints = []
        for point in segment:
            row = min(nodes, key=lambda entry: math.dist(point, entry[-2:]))
            if math.dist(point, row[-2:]) > .1:
                raise ValueError(f'{relative(pdf)}: an edge endpoint does not match a node marker')
            endpoints.append(row[0])
        edges.append(tuple(sorted(endpoints)))
    return [
        Table('Panel A — plotted nodes and page coordinates (points; y increases downward)',
              pd.DataFrame(nodes, columns=['node_id', 'feature', 'group', 'x_pt', 'y_pt']), relative(pdf)),
        Table('Panel A — plotted undirected edges',
              pd.DataFrame(sorted(set(edges)), columns=['source_node_id', 'target_node_id']), relative(pdf)),
    ]


def explanation(generated, number, xai, node, negative=False):
    pdf, = (generated/xai/'plots').glob(f'Explanation_local_subgraph_node_{node}_*_PNA.pdf')
    data = generated/xai/'data'
    tables = graph_tables(pdf, node)
    prefix = 'all_seed' if negative else 'neighbor'
    tables.append(source_table(data/f'XAI_{prefix}_correlations_node_{node}_PNA_pearson.tsv',
                               'Panel B — Pearson correlations'))
    if not negative:
        path = data/f'XAI_neighbor_delta_beta_current_vs_external_node_{node}_PNA.tsv'
        frame = load(path)
        tables.append(Table('Panel C — plotted original and external Δβ',
                            frame.loc[frame.matched_external], relative(path)))
    return Figure(number, f'PNA explanation of node {node}', tables)


def importance(generated, number, xai, node):
    path, = (generated/xai/'data').glob(f'Feature_importance_violin_node_{node}_*_PNA.tsv')
    return Figure(number, f'Feature importance for node {node}', [source_table(path, 'Feature scores')])


def render_manuscript_genomic_context(dataset):
    from post_evaluation_support.expression_publication import context

    group = dataset/'generated/manuscript_genomic_context'
    annotation, effects = [group/'data'/name for name in ('annotation.tsv', 'effects.tsv')]
    if not (annotation.is_file() and effects.is_file()):
        return
    annotations = load(annotation).set_index('CpG_ID')
    values = load(effects).set_index('CpG_ID')
    if not annotations.index.is_unique or not annotations.index.equals(values.index):
        raise ValueError(f'{group}: manuscript CpG annotation and effect rows differ')
    (group/'plots').mkdir(exist_ok=True)
    name = 'Breast Cancer' if dataset.parent.name == 'breast_cancer_analysis' else 'AML'
    context(annotations, values, group, name, panel_label='prioritised')


def genomic_context(dataset, number, is_bc):
    group = 'bc_genomic_context' if is_bc else 'aml_genomic_context'
    data = dataset/'generated/manuscript_genomic_context/data'
    if not (data/'reference_figure2_counts.tsv').is_file():
        data = dataset/'generated'/group/'data'
    return Figure(number, 'Genomic context of selected CpGs', [
        source_table(data/'reference_figure2_counts.tsv', 'Panels A–D — plotted counts and percentages'),
        source_table(data/'annotation.tsv', 'CpG annotations'),
        source_table(data/'effects.tsv', 'Original cohort effect sizes'),
        source_table(data/'candidate_gene_context_memberships.tsv', 'Distinct-gene memberships'),
    ])


def classifier_data(generated, figure):
    data = generated/'external_classification/data'
    return Figure(figure, 'Original and external cohort classification', [
        source_table(data/'candidate_cohort_performance.tsv', 'Confusion counts and performance'),
        source_table(data/'candidate_cohort_predictions.tsv', 'Sample-level predictions'),
    ])


def independent_cv_data(generated, figure, accession, cohort):
    data = generated/f'independent_classification_{accession.lower()}/data'
    count_path = data/f'{accession}_parts_C_D_confusion_counts.tsv'
    prediction_path = data/'predictions.tsv'
    counts = load(count_path).query("panel == 'B' and cohort == @cohort")
    predictions = load(prediction_path).query("cohort == @cohort and panel == 'candidates_only'")
    metrics = []
    for model in ('Random Forest', 'XGBoost', 'TabPFN3', 'TabICLv2'):
        frame = predictions.loc[predictions.model.eq(model)]
        if (frame.sample_id.duplicated().any() or set(frame.fold) != set(range(1, 6))
                or not np.array_equal(frame.predicted_label_at_0_5, frame.probability.ge(.5))):
            raise ValueError(f'{accession}: invalid cross-validation predictions for {model}')
        observed = pd.crosstab(frame.label, frame.predicted_label_at_0_5).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0)
        expected = counts.loc[counts.model.eq(model)].pivot(
            index='observed', columns='predicted', values='count')
        if not np.array_equal(observed, expected):
            raise ValueError(f'{accession}: cross-validation predictions and confusion counts disagree for {model}')
        metrics.append({'model': model, 'n_samples': len(frame),
                        'accuracy': np.trace(observed) / len(frame)})
    return Figure(figure, f'Independent {accession} cross-validation', [
        Table('Plotted confusion counts and within-class percentages', counts, relative(count_path)),
        Table('Cross-validation accuracy by model', pd.DataFrame(metrics), relative(prediction_path)),
        Table('Out-of-fold predictions', predictions.dropna(axis=1, how='all'), relative(prediction_path)),
    ])


def figure_data(dataset, macro_dir):
    g = dataset/'generated'
    bc = dataset.parent.name == 'breast_cancer_analysis'
    lp = 'xai/run1/PNA/LP' if bc else 'xai/run5/PNA/LP'
    rn = 'xai/run5/PNA/RN'
    macro = Figure('Figure 2' if bc else 'Figure S1', 'Macro-F1 across preprocessing configurations', [
        source_table(macro_dir/f'{MACRO}.tsv', 'Long-form run1 scores and cell provenance'),
        source_table(macro_dir/'validation_macro_f1_heatmap.tsv', 'Panel A — validation matrix'),
        source_table(macro_dir/'test_macro_f1_heatmap.tsv', 'Panel B — test matrix'),
    ])
    umap = Figure('Figure 3' if bc else 'Figure S3', 'UMAP of held-out feature representations', [
        source_table(g/'umap/run1/PNA/data/niapu_umap_coordinates.tsv', 'Panels A–D — coordinates and labels'),
        source_table(g/'umap/run1/PNA/data/niapu_umap_quality.tsv', 'Embedding diagnostics'),
    ])
    expression = Figure('Figure 9' if bc else 'Figure S12', 'Candidate methylation versus gene expression', [
        source_table(g/'external_gene_expression_comparision/data'/name, title) for name, title in (
            ('plotted_cpgs.tsv', 'Plotted CpG effects'), ('displayed_CpG_gene_labels.tsv', 'Plotted labels'),
            ('label_positions.tsv', 'Label positions'), ('plotted_genomic_context.tsv', 'Marker classes'))
    ], 'The plot contains 22 BC points; caption text reports 23.' if bc else 'The plot contains six AML points; caption text reports five.')
    training = g/'training_validation_accuracy/data'
    curves = []
    for model in ('GCN', 'GATv2', 'GraphSAGE', 'GraphTransformer', 'PNA'):
        for split, label in (('tr', 'training'), ('val', 'validation')):
            path = training/f'{model}_{split}_acc_mean_std.csv'
            curves.append(load(path).assign(model=model, split=label, source=relative(path)))
    histories = Figure('Figure S16' if bc else 'Figure S9', 'Training and validation accuracy across epochs', [
        Table('Epoch means and standard deviations', pd.concat(curves, ignore_index=True), relative(training)),
    ])
    venn = g/'pna_cpg_overlap/data'
    membership = load(venn/'PNA_likely_positive_cpg_membership.csv')
    regions = membership.groupby('runs', sort=False).size().rename('unique_CpGs').reset_index()
    overlap = Figure('Figure S17' if bc else 'Figure S10', 'Five-run PNA CpG overlap', [
        Table('Exclusive Venn region counts', regions, relative(venn/'PNA_likely_positive_cpg_membership.csv')),
        Table('CpG membership', membership, relative(venn/'PNA_likely_positive_cpg_membership.csv')),
        source_table(venn/'PNA_likely_positive_cpg_overlap_counts.csv', 'Counts by number of runs'),
    ], 'The plotted overlap is 341; caption text reports 373.' if bc
       else 'The plotted overlap is 254; caption text reports 259.')
    degree = Figure('Figure S14' if bc else 'Figure S13', 'CpG graph degree by NIAPU class', [
        source_table(g/'probe_degree_by_soft_label/data/degree_per_soft_label.csv', 'Class degree summaries'),
    ])
    seed_path = g/SEED_COMPARISON
    seeds = load(seed_path).dropna(subset=['Original_delta_beta', 'External_delta_beta'])
    from post_evaluation_support.seed_consensus_delta_beta import external_support_counts
    seed_plot = Figure('Figure S22' if bc else 'Figure S23', 'Seeds and five-run PNA prioritised CpGs', [
        Table('Panel A — plotted CpGs with paired effects', seeds, relative(seed_path)),
        Table('Panel B — external support counts and percentages', external_support_counts(seeds),
              relative(seed_path)),
    ])
    figures = [macro, umap, metric_data(g, 'Figure 4' if bc else 'Figure S2'),
                    delta_data(dataset, 'Figure 5' if bc else 'Figure S4', bc),
                    methylation_data(g, 'Figure 6' if bc else 'Figure S5'),
                    explanation(g, 'Figure 7' if bc else 'Figure S6', lp, 8858 if bc else 7980),
                    (independent_cv_data(g, 'Figure 8', 'GSE52865', 'GSE52865_patient_CV')
                     if bc else classifier_data(g, 'Figure S11')), expression,
                    importance(g, 'Figure S18' if bc else 'Figure S7', lp, 8858 if bc else 7980),
                    explanation(g, 'Figure S15' if bc else 'Figure S8', rn,
                                10208 if bc else 9133, negative=True),
                    histories, overlap, degree, genomic_context(dataset, 'Figure S20' if bc else 'Figure S19', bc),
                    seed_plot]
    if not bc:
        figures.append(independent_cv_data(g, 'Figure S21', 'GSE63409', 'GSE63409_donor_CV'))
    return figures


def write_workbook(path, figures):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    book = Workbook()
    index = book.active
    index.title = 'Figure index'
    index.append(['Figure', 'Description', 'Figure PDF', 'Tables', 'Notes'])
    for figure in figures:
        pdf = FIGURES_DIR/FIGURE_FILES[figure.number]
        index.append([figure.number, figure.title, relative(pdf), len(figure.tables), figure.note])
        index.cell(index.max_row, 3).hyperlink = os.path.relpath(pdf, path.parent)
        index.cell(index.max_row, 3).style = 'Hyperlink'
        index.cell(index.max_row, 1).hyperlink = f"#'{figure.number}'!A1"
        index.cell(index.max_row, 1).style = 'Hyperlink'
        sheet = book.create_sheet(figure.number)
        sheet.append([f'{figure.number} — {figure.title}'])
        sheet['A1'].font = Font(bold=True, size=13, color='244866')
        if figure.note:
            sheet.append([figure.note])
        for table in figure.tables:
            sheet.append([])
            sheet.append([table.title])
            sheet.cell(sheet.max_row, 1).font = Font(bold=True, color='244866')
            sheet.append(['Source', table.source])
            sheet.append(list(table.frame.columns))
            for cell in sheet[sheet.max_row]:
                cell.font = Font(bold=True)
            for record in table.frame.itertuples(index=False, name=None):
                sheet.append([None if pd.isna(value) else value for value in record])
            for i, col in enumerate(table.frame.columns, 1):
                dim = sheet.column_dimensions[get_column_letter(i)]
                dim.width = min(45, max(dim.width, len(col) + 2, 17))
        sheet.freeze_panes = 'B2'
    for cell in index[1]:
        cell.font = Font(bold=True)
    index.freeze_panes = 'B2'
    index.auto_filter.ref = index.dimensions
    for i, width in enumerate((16, 56, 50, 12, 72), 1):
        index.column_dimensions[get_column_letter(i)].width = width
    for cell in index['E'][1:]:
        cell.alignment = Alignment(wrap_text=True, vertical='top')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        draft = Path(temporary)/path.name
        book.save(draft)
        draft.replace(path)


def main():
    validate_pdf_catalog(FIGURES_DIR)
    datasets = [ROOT/name/DATASET[name] for name in ('breast_cancer_analysis', 'aml_analysis')]
    figures = [figure for dataset in datasets
               for figure in figure_data(dataset, prepare_macro(dataset))]
    by_number = {figure.number: figure for figure in figures}
    if len(figures) != len(FIGURE_FILES) or set(by_number) != set(FIGURE_FILES):
        raise ValueError('Expected one worksheet for each of Figures 2–9 and S1–S23')
    output = ROOT/'generated/all_figures_datasets/all_figures_datasets.xlsx'
    write_workbook(output, [by_number[number] for number in FIGURE_FILES])
    print(f'{len(figures)} figure worksheets → {relative(output)}')
