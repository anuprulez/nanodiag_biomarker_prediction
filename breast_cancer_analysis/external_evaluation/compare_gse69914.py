"""Generate GSE69914 external methylation comparisons for the ranked BC test CpGs."""
import argparse
from collections import Counter
import gzip
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

from replication_metrics import EXTERNAL, INTERNAL, annotate_candidates, external_inference

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT/'preprocess_raw_data')]
from prepare_gse69914 import read_header, select_samples
from post_evaluation_support.publication import STYLE, external_distribution_figure

ACCESSION = 'GSE69914'
GROUPS = ('Seeds', 'NIAPU alone', 'PNA prioritised')
COLORS = ('#D55E00', '#0072B2', '#B01878')
CRITERION = 'External |Δβ| ≥ 0.30, P < 0.01, FDR < 0.01, and concordant nonzero direction'


def cohort(path, wanted):
    """Stream the GEO matrix, retaining patient values only for ranked CpGs."""
    summaries, beta = [], []
    with gzip.open(path, 'rt') as source:
        samples, header = read_header(source)
        selected, _, codes = select_samples(samples, header)
        labels = {0:'Healthy normal', 1:'Tumor-adjacent normal', 2:'Breast cancer',
                  3:'BRCA1-carrier normal', 4:'BRCA1-carrier breast cancer'}
        metadata = pd.DataFrame({'sample_id':samples, 'series':ACCESSION,
                                 'group':[labels[code] for code in codes], 'status':codes,
                                 'included':[code in (0, 2) for code in codes]})
        selected_names = [samples[i] for i in selected]
        case = np.array([codes[i] == 2 for i in selected])
        for chunk in pd.read_csv(source, sep='\t', header=None, names=['CpG_ID', *samples],
                                 usecols=['CpG_ID', *selected_names], comment='!', chunksize=5000,
                                 na_values=['null', 'NULL', 'n/a'], index_col='CpG_ID'):
            chunk = chunk.loc[chunk.index.str.fullmatch(r'cg\d+')]
            if not len(chunk):
                continue
            values = chunk[selected_names]
            array = values.to_numpy(dtype=float)
            if np.isinf(array).any() or np.nanmin(array) < 0 or np.nanmax(array) > 1:
                raise ValueError('GSE69914 beta values outside [0, 1]')
            summary = pd.DataFrame(index=values.index)
            for column, mask in ((f'Healthy_{ACCESSION}', ~case), (f'BC_{ACCESSION}', case)):
                group = values.loc[:, mask]
                summary[f'{column}_mean_beta'] = group.mean(axis=1)
                summary[f'{column}_SD'] = group.std(axis=1)
                summary[f'{column}_n'] = group.count(axis=1)
            summaries.append(summary)
            beta.append(values.loc[values.index.isin(wanted)])
        source.read()
    stats = pd.concat(summaries, verify_integrity=True).reset_index()
    stats[EXTERNAL] = stats[f'BC_{ACCESSION}_mean_beta'] - stats[f'Healthy_{ACCESSION}_mean_beta']
    stats = external_inference(stats, healthy=f'Healthy_{ACCESSION}', cancer=f'BC_{ACCESSION}')
    return metadata, stats, pd.concat(beta, verify_integrity=True).T


def save(fig, folder, name, accession=ACCESSION):
    for extension in ('pdf','png','svg'):
        fig.savefig(folder/f'{name}_{accession}.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


def draw_venn(ax, sets, colors=COLORS):
    counts = Counter(tuple(probe in sites for sites in sets) for probe in set.union(*sets))
    for center, color in zip([(-.67,.35),(.67,.35),(0,-.64)], colors):
        ax.add_patch(Circle(center, 1.1, fc=to_rgba(color,.15), ec=color, lw=1.6))
    positions = {(1,0,0):(-1.18,.53), (0,1,0):(1.18,.53), (0,0,1):(0,-1.25),
                 (1,1,0):(0,.82), (1,0,1):(-.65,-.50), (0,1,1):(.65,-.50), (1,1,1):(0,-.10)}
    for region, position in positions.items():
        ax.text(*position, str(counts[region]), ha='center', va='center')
    for name, sites, color, position in zip(GROUPS, sets, colors, [(-1.05,1.54),(1.05,1.54),(0,-1.92)]):
        ax.text(*position, f'{name} ({len(sites)})', color=color, ha='center')
    ax.set(xlim=(-2.2,2.2), ylim=(-2.06,1.74), aspect='equal')
    ax.axis('off')


def plot_ranked(groups, output, flag, label, name, accession):
    fig, ax = plt.subplots(figsize=(8,4.7), layout='constrained')
    for rows, group, color in zip(groups, GROUPS, COLORS):
        k = [0, *rows.k]
        all_count = [0, *rows[flag].cumsum()]
        new_count = [0, *rows[f'new_{flag}'].cumsum()]
        ax.step(k, all_count, where='post', ls='--', alpha=.5, color=color)
        ax.step(k, new_count, where='post', color=color,
                label=f'{group}: {all_count[-1]} total, +{new_count[-1]} new')
        added = rows[rows[f'new_{flag}']]
        ax.scatter(added.k, added[f'cumulative_new_{flag}'], color=color, s=9)
    ax.set(xlabel='Top k unique CpGs within each group', ylabel=f'Cumulative CpGs {label}',
           title=f'{accession}: {label.capitalize()}')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.2)
    ax.legend(loc='upper left', frameon=False)
    ax.text(.5,.015,'Solid: new to earlier groups in seed → NIAPU → PNA order. Dashed: all matches.',
            transform=ax.transAxes, ha='center', fontsize=8)
    save(fig, output, name, accession)


def plot_composite(table, groups, summary, sets, output, accession=ACCESSION, effect_threshold=.30):
    cohort = accession.split('_intersection_ge_')[0]
    ink, muted = '#161616', '#383838'
    style = {**STYLE, 'text.color':ink, 'axes.labelcolor':ink}
    tcga = cohort == 'TCGA-BRCA'
    colors = ('#B74300', '#005DA0', '#93005B') if tcga else COLORS
    title = f'Breast cancer external methylation support · {cohort}'
    if tcga:
        title = 'Breast cancer: TCGA-BRCA external cohort comparison'
        style.update({'font.size': 15, 'axes.labelsize': 19, 'xtick.labelsize': 15, 'ytick.labelsize': 15})
    with plt.rc_context(style):
        fig = plt.figure(figsize=(13, 9))
        fig.text(.5, .96, title,
                 ha='center', va='center', fontsize=23 if tcga else 18)
        fig.text(.5, .91, f'External |Δβ| ≥ {effect_threshold:.2f}   ·   P < 0.01   ·   FDR < 0.01   ·   Concordant nonzero effects',
                 ha='center', color=muted, fontsize=16 if tcga else 13)
        fig.add_artist(Line2D([.04,.96],[.88,.88],transform=fig.transFigure,
                              color='#CBD6DE',lw=.8))
        a = fig.add_axes([.085,.205,.425,.615])
        b = fig.add_axes([.565,.585,.395,.215])
        c = fig.add_axes([.56,.055,.405,.42])
        for x,y,title in [(.297,.835,'A   Methylation effects by cohort'),
                          (.762,.835,'B   External support by group'),
                          (.762,.497,'C   Overlap of supported CpGs')]:
            fig.text(x,y,title,ha='center',fontsize=18 if tcga else 15)
        limit = max(.60, table[[INTERNAL,EXTERNAL]].abs().max().max()+.04)
        if tcga:
            a.axhspan(-effect_threshold, effect_threshold, color='#DCE4ED', zorder=0)
        a.axhline(0,color='#cdd7de',lw=.75)
        a.axvline(0,color='#cdd7de',lw=.75)
        a.axline((0,0),slope=1,color='#45576A' if tcga else '#8195a5',lw=.9,ls=':')
        for threshold in (-effect_threshold,effect_threshold):
            a.axhline(threshold,color='#45576A' if tcga else '#8195a5',ls='--',lw=.85)
        markers = ['^','o','D']
        for i,(rows,name,color) in enumerate(zip(groups,GROUPS,colors)):
            measured = rows.loc[rows.measured]
            for accepted in (False,True):
                subset = measured.loc[measured.within_criterion.eq(accepted)]
                a.scatter(subset[INTERNAL],subset[EXTERNAL],marker=markers[i],
                          s=[48,42,15][i],zorder=[5,3,4][i],
                          facecolor=color if accepted else 'none',edgecolor=color,
                          lw=.8,alpha=.96)
            total = int(summary.loc[name,'measured'])
            passed = int(summary.loc[name,'within_criterion'])
            fraction = passed / total if total else 0
            y = 2-i
            b.barh(y,1,height=.29,color='white',edgecolor=color,lw=1)
            b.barh(y,fraction,height=.29,color=color)
            b.text(0,y+.24,name,color=color,va='bottom')
            value = f'{passed} / {total}  ({fraction:.1%})' if total else 'No measurements'
            b.text(1,y+.24,value,ha='right',va='bottom')
        b.set(xlim=(0,1),ylim=(-.25,2.85))
        b.axis('off')
        a.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect='equal',
              xlabel='GSE66695 Δβ',ylabel=f'{cohort} Δβ')
        a.spines[['top','right']].set_visible(False)
        a.spines[['bottom','left']].set_color('#99aab6')
        a.legend(handles=[Line2D([],[],marker=m,ms=6,color=color,ls='none',label=name)
                          for m,name,color in zip(markers,GROUPS,colors)],
                 loc='upper left',frameon=False,fontsize=14 if tcga else 12,handletextpad=.3)
        fig.text(.297,.105,'External cohort criterion met (filled) or not met (open)',
                 ha='center',fontsize=14 if tcga else 12)
        draw_venn(c,sets,colors)
        if not tcga and '_intersection_ge_' in accession:
            fig.text(.5,.015,'PNA CpGs common to all five runs',ha='center',fontsize=12,color=muted)
        save(fig, output, 'test_seeds_pna_external_support_composite', accession)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT/'data_corr_0.2_knn_n_3000_n_neg_10000')
    parser.add_argument('--matrix', type=Path, default=ROOT/'external_evaluation/raw'/f'{ACCESSION}_series_matrix.txt.gz')
    args = parser.parse_args()
    output = args.folder/'generated/consensus_delta_beta'
    data, plots = output/'data', output/'plots'
    ranked = pd.read_table(data/'bc_seeds_niapu_pna_within_criterion_top_k.tsv')[
        ['group','CpG_ID','k','ranking_score','ranking_method',INTERNAL]]
    ranked['group'] = ranked.group.replace({'Test seeds':'Seeds'})
    if ranked.duplicated(['group','CpG_ID']).any() or set(ranked.group)!=set(GROUPS):
        raise ValueError('Expected three unique ranked CpG lists')
    metadata, stats, beta = cohort(args.matrix, set(ranked.CpG_ID))
    metadata['label'] = metadata.status.eq(2).astype(int)
    export_comparison(output, ranked, metadata, stats, beta, ACCESSION)


def export_comparison(output, ranked, metadata, stats, beta, accession, *, lesion='BC', control_label=None, effect_threshold=.30):
    data, plots = output/'data', output/'plots'
    for folder in (data,plots):
        folder.mkdir(parents=True,exist_ok=True)
    print(metadata.groupby(['group','included']).size().to_string(), flush=True)
    stats.to_csv(data/f'external_cpg_statistics_{accession}.tsv.gz',sep='\t',index=False)
    metadata.to_csv(data/f'external_samples_{accession}.tsv',sep='\t',index=False)
    table = ranked.merge(stats,on='CpG_ID',how='left',validate='many_to_one')
    table['measured'] = table[f'Healthy_{accession}_n'].gt(0) & table[f'BC_{accession}_n'].gt(0)
    table = annotate_candidates(table,effect_threshold=effect_threshold,p_value_threshold=.01,fdr_threshold=.01)
    table['within_criterion'] = table.Meets_exploratory_criterion & table.External_testable.eq(True)
    groups = [table.loc[table.group.eq(name)].sort_values('k').copy() for name in GROUPS]
    summary = table.groupby('group').agg(total=('CpG_ID','size'), measured=('measured','sum'),
                                         within_criterion=('within_criterion','sum')).loc[list(GROUPS)]
    for flag,label,name in [('measured','measured in both groups','bc_seeds_niapu_pna_external'),
                            ('within_criterion','within external criterion','bc_seeds_niapu_pna_within_criterion')]:
        seen = set()
        sets = []
        for rows,group in zip(groups,GROUPS):
            sites = set(rows.loc[rows[flag],'CpG_ID'])
            rows[f'new_{flag}'] = rows[flag] & ~rows.CpG_ID.isin(seen)
            rows[f'cumulative_new_{flag}'] = rows[f'new_{flag}'].cumsum()
            rows[f'cumulative_{flag}'] = rows[flag].cumsum()
            summary.loc[group,f'new_{flag}'] = len(sites-seen)
            seen.update(sites)
            sets.append(sites)
        member = pd.DataFrame({'CpG_ID':sorted(seen)})
        for group,sites in zip(GROUPS,sets):
            member[group] = member.CpG_ID.isin(sites)
        member.to_csv(data/f'{name}_venn_cpgs_{accession}.tsv',sep='\t',index=False)
        fig, ax = plt.subplots(figsize=(7,5.5),layout='constrained')
        ax.set_title(f'{accession}: CpGs {label}')
        draw_venn(ax,sets)
        save(fig,plots,f'{name}_venn',accession)
        plot_ranked(groups,plots,flag,label,f'{name}_top_k',accession)
    pd.concat(groups).to_csv(data/f'bc_seeds_niapu_pna_top_k_{accession}.tsv',sep='\t',index=False)
    summary.to_csv(data/f'bc_seeds_niapu_pna_external_summary_{accession}.tsv',sep='\t')
    print(summary.to_string(),flush=True)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for i,(group,color) in enumerate(zip(GROUPS,COLORS)):
        row=summary.loc[group]
        ax.barh(i,row.measured,color=color,height=.57)
        ax.barh(i,row.total-row.measured,left=row.measured,color=to_rgba(color,.17),height=.57)
        ax.text(row.total+8,i,f'{row.measured}/{row.total}',va='center')
    ax.set(yticks=range(3),yticklabels=GROUPS,xlabel='Unique CpGs',xlim=(0,summary.total.max()*1.19),
           title=f'{accession}: CpGs measured in normal and cancer tissue')
    ax.invert_yaxis()
    save(fig,plots,'bc_seeds_niapu_pna_external_overlap',accession)
    plot_composite(table,groups,summary,[set(rows.loc[rows.within_criterion,'CpG_ID']) for rows in groups],plots,accession,effect_threshold)
    panel = groups[-1].loc[groups[-1].within_criterion].copy()
    if not panel.empty:
        panel = panel.rename(columns={INTERNAL:'Internal_delta_beta',EXTERNAL:'External_delta_beta'})
        dist=output.parent/'external_delta_beta'
        for part in ('data','plots'):
            (dist/part).mkdir(parents=True,exist_ok=True)
        meta=metadata.loc[metadata.included].set_index('sample_id')
        beta=beta.loc[meta.index,panel.CpG_ID]
        np.testing.assert_allclose(beta.loc[meta.label.eq(1)].mean()-beta.loc[meta.label.eq(0)].mean(),
                                   panel.External_delta_beta,atol=1e-10,rtol=0)
        panel.to_csv(dist/'data'/f'selected_cpgs_{accession}.tsv',sep='\t',index=False)
        beta.to_csv(dist/'data'/f'external_beta_{accession}.tsv.gz',sep='\t')
        meta.to_csv(dist/'data'/f'external_samples_{accession}.tsv',sep='\t')
        if accession == 'TCGA-BRCA':
            from post_evaluation_support.publication import save_tcga_distributions
            save_tcga_distributions(dist, panel, beta, meta)
            return
        figure=external_distribution_figure(panel,beta,meta,lesion,group_label='prioritised',
                                            control_label=control_label or ('Normal breast' if accession=='GSE52865' else 'Healthy'))
        figure.suptitle(f'{lesion if lesion != "BC" else "Breast cancer"} prioritised CpGs · {accession}',fontsize=18)
        save(figure,dist/'plots','external_methylation_cohort_distribution',accession)


if __name__ == '__main__':
    main()
