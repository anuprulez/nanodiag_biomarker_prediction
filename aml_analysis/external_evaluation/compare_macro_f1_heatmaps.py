#!/usr/bin/env python3
"""Compare exported model macro-F1 scores across preprocessing folders."""
import argparse
import json
import os
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r'^data_corr_([0-9.eE+-]+)_knn_n_(\d+)_n_neg_(\d+)(?:_\d+)?$')
MODEL_ORDER = ('PNA', 'GCN', 'GraphSAGE', 'GATv2', 'GraphTransformer', 'TabPFN', 'TabICL', 'XGBoost', 'CatBoost')
ALIASES = {'GraphSage': 'GraphSAGE', 'GATV2': 'GATv2', 'TabICLv2': 'TabICL'}


def relative(path):
    return Path(os.path.relpath(path, ROOT.parent)).as_posix()


def read_folder(folder):
    """Read validation and test macro-F1 from each model's Optuna export."""
    folder = Path(folder).resolve()
    match = PATTERN.fullmatch(folder.name)
    if not match:
        raise ValueError(f'Cannot infer preprocessing parameters from {folder.name}')
    rows = {}
    for path in sorted(folder.glob('generated/optuna/*/test_metrics.json')):
        metrics = json.loads(path.read_text())
        model = metrics.get('model', path.parent.name)
        model = ALIASES.get(model, model)
        source = relative(path)
        if model in rows:
            raise ValueError(f'{source}: duplicate Optuna export for {model}')
        row = dict(model=model, trial=metrics.get('trial'), input_fingerprint=metrics.get('input_fingerprint'), source_file=source, source_scope='optuna')
        for split, value in (('validation', metrics.get('best_val_macro_f1')),
                             ('test', (metrics.get('test') or {}).get('macro_f1'))):
            if value is not None:
                value = float(value)
                if not 0 <= value <= 1:
                    raise ValueError(f'{source}: {split} macro-F1 must lie in [0, 1]')
            row[f'{split}_macro_f1'] = value
            row[f'{split}_source_file'] = source if value is not None else ''
        rows[model] = row
    if not rows:
        raise FileNotFoundError(f'{relative(folder)}: no generated/optuna/*/test_metrics.json exports')
    table = pd.DataFrame(rows.values())
    table.insert(0, 'folder', folder.name)
    return table


def order_configurations(configurations):
    """Show correlation sweeps, then neighbour sweeps, then unknown-count sweeps."""
    configs = pd.DataFrame(configurations).copy()
    def group(row):
        if row.num_neighbours == 3000 and row.num_unknown == 10000:
            return 0
        if row.corr == .33 and row.num_unknown == 10000:
            return 1
        if row.corr == .33:
            return 2
        return 3
    configs['configuration_group'] = [group(row) for row in configs.itertuples()]
    configs['_sweep_value'] = [row.corr if row.configuration_group == 0
                               else row.num_neighbours if row.configuration_group == 1
                               else row.num_unknown for row in configs.itertuples()]
    return configs.sort_values(['configuration_group', '_sweep_value', 'corr',
                                'num_neighbours', 'num_unknown']).drop(columns='_sweep_value')


def compare_heatmaps(folders, output, models=None):
    output = Path(output)
    frames, skipped = [], []
    folders = list(dict.fromkeys(Path(folder).resolve() for folder in folders))
    configurations = []
    for folder in folders:
        match = PATTERN.fullmatch(folder.name)
        if not match:
            raise ValueError(f'Cannot infer preprocessing parameters from {folder.name}')
        base = folder.name[:match.end(3)]
        configurations.append(dict(folder=base, corr=float(match[1]),
                                   num_neighbours=int(match[2]), num_unknown=int(match[3])))
        try:
            frames.append(read_folder(folder).rename(columns={"folder": "source_folder"}).assign(folder=base))
        except FileNotFoundError as error:
            skipped.append(str(error))
            print(f'Missing Optuna data (shown as N/A): {error}', flush=True)
    if not frames:
        raise FileNotFoundError('No usable Optuna metrics exports in the selected folders')
    table = pd.concat(frames, ignore_index=True)
    if models:
        table = table.loc[table.model.isin([ALIASES.get(model, model) for model in models])]
    if table.empty:
        raise ValueError('No selected models occur in the heatmap exports')
    # Keep test paired with the validation winner. On ties prefer the unsuffixed folder.
    table = table.sort_values(['folder', 'model', 'validation_macro_f1', 'source_folder'],
                              ascending=[True, True, False, True], na_position='last')
    table['selected'] = ~table.duplicated(['folder', 'model'])
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output/'optuna_folder_scores.tsv', sep='\t', index=False)
    table = table.loc[table.selected].copy()
    configs = order_configurations(configurations).drop_duplicates('folder')
    order = [model for model in MODEL_ORDER if model in set(table.model)]
    order += sorted(set(table.model)-set(order))
    # Keep selected folders without Optuna exports visible, with explicitly missing scores.
    index = pd.MultiIndex.from_product([configs.folder, order], names=['folder', 'model'])
    table = table.set_index(['folder', 'model']).reindex(index).reset_index()
    for key in ('corr', 'num_neighbours', 'num_unknown', 'configuration_group'):
        table[key] = table.folder.map(configs.set_index('folder')[key])
    available_folders = {frame.folder.iloc[0] for frame in frames}
    for index in table.index[table.source_scope.isna()]:
        table.at[index, 'source_scope'] = ('missing_optuna_model' if table.at[index, 'folder'] in available_folders else 'missing_optuna_exports')
    table['missing_reason'] = [
        'No Optuna macro-F1 for this model' if pd.isna(val) and pd.isna(test)
        else 'No Optuna validation macro-F1' if pd.isna(val)
        else 'No Optuna test macro-F1' if pd.isna(test) else ''
        for val, test in zip(table.validation_macro_f1, table.test_macro_f1)]
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output/'validation_test_macro_f1_by_preprocessing.tsv', sep='\t', index=False)
    provenance = dict(source_selection='Optuna generated/optuna/<model>/test_metrics.json: highest best_val_macro_f1 per configuration and model, paired test.macro_f1 from same file. Ties use first folder in lexical order',
                      skipped_folders=skipped,
                      sources=table[['folder', 'source_file', 'source_scope', 'validation_source_file', 'test_source_file']].drop_duplicates().to_dict('records'))
    (output/'macro_f1_sources.json').write_text(json.dumps(provenance, indent=2)+'\n')
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titleweight': 'normal', 'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, axes = plt.subplots(1, 2, figsize=(max(13, len(order)*1.65), max(5, len(configs)*.58+2.8)),
                                 layout='constrained', sharey=True)
        cmap = plt.colormaps['YlGnBu'].copy();cmap.set_bad('#dddddd')
        try:
            for ax, key, title in zip(axes, ('validation_macro_f1', 'test_macro_f1'),
                                      ('A. Validation macro-F1', 'B. Test macro-F1')):
                matrix = table.pivot(index='folder', columns='model', values=key).reindex(index=configs.folder, columns=order)
                matrix.to_csv(output/f'{key}_heatmap.tsv', sep='\t', index_label='folder')
                values = matrix.to_numpy(float)
                image = ax.imshow(np.ma.masked_invalid(values), aspect='auto', cmap=cmap, vmin=0, vmax=1)
                ax.set_title(title, loc='center', pad=14, fontsize=16, fontweight='normal')
                ax.set_xticks(range(len(order)), order, rotation=40, ha='right')
                labels = [f'corr={row.corr:g} | neighbours={row.num_neighbours} | unknown={row.num_unknown}' for row in configs.itertuples()]
                ax.set_yticks(range(len(configs)), labels)
                groups = configs.configuration_group.to_numpy()
                for boundary in np.flatnonzero(groups[1:] != groups[:-1]) + .5:
                    ax.axhline(boundary, color='white', linewidth=2)
                ax.set_xlabel('Model')
                for i in range(len(configs)):
                    for j in range(len(order)):
                        value = values[i,j]
                        color = 'white' if np.isfinite(value) and value>.65 else '#222222'
                        ax.text(j, i, f'{value:.3f}' if np.isfinite(value) else 'N/A', ha='center', va='center', color=color, fontsize=10)
                ax.grid(False)
            axes[0].set_ylabel('Preprocessing parameters')
            fig.colorbar(image, ax=axes, label='Macro-F1', shrink=.75, ticks=np.linspace(0,1,6))
            cohort = 'AML' if ROOT.name=='aml_analysis' else 'Breast Cancer'
            fig.suptitle(f'{cohort}: Model macro-F1 across data preprocessing configurations', fontsize=18, fontweight='normal')
            for ext in ('pdf', 'svg', 'png'):
                fig.savefig(output/f'validation_test_macro_f1_by_preprocessing.{ext}', dpi=300, facecolor='white')
        finally:
            plt.close(fig)
    print(f'Compared {len(configs)} preprocessing folders and {len(order)} models -> {relative(output)}', flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folders', nargs='+', type=Path)
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--output', type=Path, default=ROOT/'external_evaluation')
    args = parser.parse_args()
    folders = args.folders or sorted(path for path in ROOT.iterdir()
                                     if path.is_dir() and PATTERN.fullmatch(path.name))
    folders = [folder if folder.is_absolute() else ROOT/folder for folder in folders]
    compare_heatmaps(folders, args.output, args.models)


if __name__ == '__main__':
    main()
