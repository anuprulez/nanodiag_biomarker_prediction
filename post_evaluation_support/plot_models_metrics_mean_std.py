"""Create separate model metric figures from archived runs; preserve existing plots."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    'aml_analysis': 'data_corr_0.2_knn_n_3000_n_neg_10000',
    'breast_cancer_analysis': 'data_corr_0.33_knn_n_3000_n_neg_10000',
}
METRICS = {
    'best_val_acc': 'Validation accuracy', 'best_val_macro_f1': 'Validation macro-F1',
    'te_acc': 'Test accuracy', 'te_f1_macro': 'Test macro-F1', 'te_f1_weighted': 'Weighted F1',
    'te_f1_micro': 'Micro F1', 'te_precision': 'Precision (weighted)',
    'te_recall': 'Recall (weighted)',
}


def create(disease, title):
    import sys
    sys.path.insert(0, str(ROOT))
    from experiment_records import aggregation_snapshot
    base = ROOT / disease / CONFIG[disease]
    runs = [base / 'runs' / f'run{i}' for i in range(1, 6)]
    with aggregation_snapshot(base, 'models_vs_metrics', runs, output=base/'generated'):
        render(disease, title)


def render(disease, title, *, base=None, runs=None, models=None, find_outputs=None):
    base = Path(base) if base is not None else ROOT / disease / CONFIG[disease]
    runs = list(runs or [base / 'runs' / f'run{i}' for i in range(1, 6)])
    if len(runs) < 2:
        raise ValueError('The sample SD heatmap needs at least two completed runs')
    old = base / 'generated'
    models = list(models or json.loads((runs[0] / 'run.json').read_text())['models'])
    output = old / 'models_vs_metrics_mean_std'
    (output / 'data').mkdir(parents=True, exist_ok=True)
    (output / 'plots').mkdir(exist_ok=True)
    rows, sources = [], []
    for run in runs:
        manifest = json.loads((run / 'run.json').read_text())
        for model in models:
            assert model in manifest['models'], (run, model)
            pattern = f'all_metrics_{model}.json'
            paths = find_outputs(run, pattern) if find_outputs else list((run/'generated').rglob(pattern))
            assert len(paths) == 1, (run, model, paths)
            path = paths[0]
            values = json.loads(path.read_text())
            sources.append(dict(path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            for metric in METRICS:
                if metric == 'best_val_macro_f1':
                    value = values.get(metric, values.get('validation', {}).get('macro_f1'))
                    if value is None:
                        rows.append(dict(model=model, run=run.name, metric=metric, value=np.nan))
                        continue
                else:
                    value = values[metric]
                if isinstance(value, list):
                    value = value[-1]
                value = float(value)
                assert np.isfinite(value) and 0 <= value <= 1, (path, metric, value)
                rows.append(dict(model=model, run=run.name, metric=metric, value=value))
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(['model', 'run', 'metric']).any()
    summary = frame.groupby(['model', 'metric'], sort=False).value.agg(mean='mean', std='std', n_runs='count').reset_index()
    legacy = frame[frame.metric.ne('best_val_macro_f1')]
    assert len(frame) == len(models) * len(runs) * len(METRICS)
    existing_path = old / 'data/accuracy_metrics_by_run.csv'
    if existing_path.is_file():
        existing = pd.read_csv(existing_path)
        existing = existing[existing.model.isin(models) & existing.run.isin([run.name for run in runs])]
        check = legacy.merge(existing, on=['model', 'run', 'metric'],
                             suffixes=('_new', '_old'), validate='one_to_one')
        assert len(check) == len(existing) == len(legacy)
        np.testing.assert_allclose(check.value_new, check.value_old, atol=1e-14, rtol=0)
    summary.loc[summary.n_runs.ne(len(runs)), ['mean', 'std']] = np.nan
    frame.to_csv(output / 'data/metrics_by_run.tsv', sep='\t', index=False)
    summary.to_csv(output / 'data/metrics_mean_sample_std.tsv', sep='\t', index=False)
    means = summary.pivot(index='model', columns='metric', values='mean').loc[models, list(METRICS)].to_numpy()
    stds = summary.pivot(index='model', columns='metric', values='std').loc[models, list(METRICS)].to_numpy()
    counts = summary.pivot(index='model', columns='metric', values='n_runs').loc[models, list(METRICS)].to_numpy()
    incomplete = counts != len(runs)
    means[incomplete] = np.nan
    stds[incomplete] = np.nan
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 17, 'axes.titlesize': 21, 'axes.labelsize': 18, 'xtick.labelsize': 17, 'ytick.labelsize': 17})
    fig, ax = plt.subplots(figsize=(22, 10))
    cmap = plt.get_cmap('YlGnBu').with_extremes(bad='#eeeeee')
    im = ax.imshow(means, vmin=0, vmax=1, cmap=cmap, aspect='auto')
    ax.set_xticks(range(len(METRICS)), list(METRICS.values()), rotation=25, ha='right')
    ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(METRICS)):
            if incomplete[i, j]:
                ax.text(j, i, 'N/A', ha='center', va='center', fontsize=17)
                continue
            r, g, b, _ = cmap(means[i, j])
            color = 'black' if .299*r + .587*g + .114*b > .55 else 'white'
            ax.text(j, i, f'{means[i,j]:.3f} ± {stds[i,j]:.3f}', ha='center', va='center', color=color, fontsize=17)
    ax.set_xticks(np.arange(-.5, len(METRICS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(models), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=.8)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.set_title(f'{title}: Models vs metrics\nMean ± sample SD across {len(runs)} runs', fontsize=27, pad=22)
    fig.colorbar(im, ax=ax, label='Mean metric score', fraction=.035, pad=.025)
    fig.tight_layout()
    save(fig, output, 'Models_vs_metrics_mean_std')
    fig, axes = plt.subplots(2, 4, figsize=(25, 13))
    colors = plt.get_cmap('tab10')(np.arange(len(models)))
    for j, (metric, label) in enumerate(METRICS.items()):
        ax = axes.flat[j]
        for i, model in enumerate(models):
            if incomplete[i, j]:
                ax.text(i, .05, 'N/A', ha='center', fontsize=12)
                continue
            values = frame.loc[frame.model.eq(model) & frame.metric.eq(metric), 'value'].to_numpy()
            ax.scatter(i + np.linspace(-.1, .1, len(values)), values, color=colors[i], s=17, alpha=.4)
            ax.errorbar(i, means[i, j], yerr=stds[i, j], fmt='o', color=colors[i], capsize=4, markersize=6, linewidth=1.7)
        ax.set_xticks(range(len(models)), models, rotation=55, ha='right', fontsize=14)
        ax.set_ylim(0, 1.04)
        ax.set_title(label)
        ax.set_ylabel('Metric score')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'{title}: Models vs metrics — mean ± SD', fontsize=29)
    fig.text(.5, .015, 'Large points show the mean, bars show ±1 sample SD, and faint points show individual runs.',
             ha='center', fontsize=16)
    fig.tight_layout(rect=(0, .04, 1, .95))
    save(fig, output, 'Models_vs_metrics_mean_std_errorbars')
    (output / 'data/validation.json').write_text(json.dumps(dict(status='passed', models=models, metrics=list(METRICS), n_runs=len(runs), sd_ddof=1, matches_existing_run_data=True if existing_path.is_file() else None, sources=sources), indent=2) + '\n')
    (output / 'README.md').write_text(f'# {title}: Models vs metrics\n\nIncludes {len(models)} models and {len(METRICS)} metrics across {len(runs)} archived runs. Validation macro-F1 comes from the chosen checkpoint for each run. N/A indicates that a metric is missing from one or more run archives. List-valued test accuracy uses its final entry. SD is the sample standard deviation (ddof=1), not the standard error or a confidence interval. Colors show means on a fixed 0–1 scale. Error bars show mean ± one sample SD; faint points show individual runs. No significance claim is inferred from SD overlap.\n\nSee `data/metrics_by_run.tsv` for individual scores and `data/metrics_mean_sample_std.tsv` for the plotted summaries.\n')
    print(title, ':', len(models), 'models;', len(frame), 'verified observations;', output)


def save(fig, output, stem):
    for extension in ('pdf', 'png', 'svg'):
        fig.savefig(output / 'plots' / f'{stem}.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    create('breast_cancer_analysis', 'Breast Cancer')
    create('aml_analysis', 'AML')
