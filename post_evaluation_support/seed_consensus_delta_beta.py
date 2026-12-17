"""Compare retained seeds and five-run PNA consensus CpGs across cohorts."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from . import external_evaluation_root
from .selected_candidates import group_folder

STEM = 'delta_beta_stringent_seeds_and_pna_lp_five_runs'
ORIGINAL = 'Original_delta_beta'
EXTERNAL = 'External_delta_beta'
GROUPS = (
    ('Seed', 'Seed', 'o', '#24577a'),
    ('PNA_LP_all_five_runs', 'PNA prioritised CpGs', '^', '#a24b2b'),
)


def render(config, runs, selected, metrics, *, disease, seed_id, seed_delta):
    """Build the plot and its CpG table from the same five runs as the candidate panel."""
    if len({run.name for run in runs}) != 5:
        raise ValueError('The seed comparison requires five distinct PNA runs')
    dataset = Path(config.p_base).resolve()
    output = dataset/'generated'
    group = group_folder(output, 'consensus_delta_beta')
    suffix = 'PNA_' + dataset.name.removeprefix('data_')

    manifest = pd.read_csv(config.p_split_manifest)
    seeds = manifest.loc[manifest.source.eq('seed'), 'feature_name'].str.split('_').str[0].unique()
    seed_effect = pd.read_table(config.p_seeds).set_index(seed_id)[seed_delta].loc[seeds]
    seed_effect.index.name = 'CpG_ID'

    effects = []
    for run in runs:
        source = output/'evaluation'/run.name/f'likely_positive_all_predictions_{suffix}.tsv'
        calls = pd.read_table(source)
        sites = calls.loc[calls.prediction_group.eq('likely_positive') & calls.pred_labels.eq(2)]
        by_cpg = sites.groupby('CpG_ID')[metrics.INTERNAL]
        if by_cpg.nunique().gt(1).any():
            raise ValueError(f'{source}: conflicting original effects for a CpG')
        effects.append(by_cpg.first().rename(run.name))
    per_run = pd.concat(effects, axis=1, join='inner')
    lp_effect = per_run.mean(axis=1, skipna=False)
    membership = pd.read_csv(group/'data/PNA_likely_positive_cpg_membership.csv')
    if set(lp_effect.index) != set(membership.loc[membership.n_runs.eq(5), 'cpg']):
        raise ValueError('PNA prediction tables disagree with the five-run overlap export')

    external_path = external_evaluation_root(dataset.parent)/'results/shared_cpg_statistics.tsv'
    external = metrics.external_inference(pd.read_table(external_path)).set_index('CpG_ID')
    fields = [metrics.EXTERNAL, 'External_p_value', 'External_FDR', 'External_testable']
    table = pd.concat([
        seed_effect.rename(metrics.INTERNAL).to_frame().assign(Seed=True, PNA_LP_all_five_runs=False),
        lp_effect.rename(metrics.INTERNAL).to_frame().assign(Seed=False, PNA_LP_all_five_runs=True),
    ]).join(external[fields]).sort_index()
    if not np.isfinite(table[metrics.INTERNAL]).all():
        raise ValueError('Some seed or five-run PNA CpGs lack an original-cohort effect')

    table = metrics.annotate_candidates(table, effect_threshold=.30, fdr_threshold=.01,
                                        p_value_threshold=.01)
    paired = np.isfinite(table[metrics.EXTERNAL])
    passing = table.Meets_exploratory_criterion & table.External_testable.eq(True)
    if set(table.index[passing & table.PNA_LP_all_five_runs]) != set(selected.CpG_ID):
        raise ValueError('PNA CpGs passing the stringent criterion disagree with the candidate panel')
    table['Criteria_status'] = np.select(
        [passing, ~paired, ~table.External_testable.eq(True)],
        ['Pass', 'External delta beta unavailable', 'External inference unavailable'],
        default='Outside criterion',
    )
    table = table[['Seed', 'PNA_LP_all_five_runs', metrics.INTERNAL, *fields[:3], 'Criteria_status']]
    table = table.rename(columns={metrics.INTERNAL: ORIGINAL, metrics.EXTERNAL: EXTERNAL})
    plot(table.loc[paired], group/'plots', disease)
    table.to_csv(group/'data'/f'{STEM}.tsv', sep='\t')


def plot(table, output, disease):
    passing = table.Criteria_status.eq('Pass')
    limit = np.ceil((table[[ORIGINAL, EXTERNAL]].abs().to_numpy().max() + .04) * 5) / 5
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11, 'pdf.fonttype': 42,
                         'axes.edgecolor': '#484d53', 'axes.labelcolor': '#24282c',
                         'xtick.color': '#484d53', 'ytick.color': '#484d53', 'axes.grid': False,
                         'axes.facecolor': 'white', 'axes.labelsize': 11,
                         'xtick.labelsize': 11, 'ytick.labelsize': 11}):
        fig, ax = plt.subplots(figsize=(8, 8))
        try:
            fig.subplots_adjust(left=.14, right=.96, bottom=.125, top=.855)
            ax.axhspan(-.30, .30, color='#f3f4f5', zorder=0)
            for cutoff in (-.30, .30):
                ax.axhline(cutoff, color='#9ca2a8', lw=.85, ls=':')
            ax.plot([-limit, limit], [-limit, limit], ls='--', lw=1, color='#747b82', zorder=1)
            ax.axhline(0, color='#bec2c6', lw=.7, zorder=1)
            ax.axvline(0, color='#bec2c6', lw=.7, zorder=1)
            for flag, label, marker, color in GROUPS:
                for passed, status in [(True, 'within criterion'), (False, 'outside criterion')]:
                    mask = table[flag] & passing.eq(passed)
                    ax.scatter(table.loc[mask, ORIGINAL], table.loc[mask, EXTERNAL], marker=marker,
                               s=43 if passed else 30, facecolors=color if passed else 'none',
                               edgecolors='white' if passed else color, linewidths=.55 if passed else .85,
                               alpha=.96 if passed else .68, zorder=3 if passed else 2,
                               label=f'{label} | {status} (n = {mask.sum()})')
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal',
                   xlabel='Original cohort Δβ', ylabel='External cohort Δβ')
            ax.xaxis.set_major_locator(MultipleLocator(.2))
            ax.yaxis.set_major_locator(MultipleLocator(.2))
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(loc='lower right', fontsize=9, frameon=True, facecolor='white',
                      edgecolor='#dedfe1', framealpha=.97)

            fig.text(.55, .955, f'{disease}: Comparison of seeds with PNA-prioritised CpG sites',
                     fontsize=15, weight='normal', ha='center', color='#24282c')
            fig.text(.55, .92, 'Seed CpGs and PNA likely-positive CpGs in all five runs',
                     ha='center', fontsize=11)
            fig.text(.55, .892, 'Criterion   |External Δβ| ≥ 0.30, P < 0.01, FDR < 0.01, matching nonzero direction',
                     ha='center', color='#444d57', fontsize=10)
            for ext in ('png', 'pdf'):
                fig.savefig(output/f'{STEM}.{ext}', dpi=300, facecolor='white')
        finally:
            plt.close(fig)
