"""Generate EWAS benchmarking reports after fitting the original and replication arrays."""
from . import external_evaluation_root
from .ewas_benchmark import layout, METHODS, KLIST, write, sources
from .aml_cross_cohort_comparison import symbol_mapper
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc
import json

COLORS = ['#43586B','#7c58ac','#bc5019','#087c82']
NAMES = {'bc':('Breast cancer','GSE52865','TCGA-BRCA'),'aml':('AML','GSE63409','GSE15061')}


def graph(d):
    import torch
    root,ds,g,out = layout(d)
    pre = ds/'preprocessed'
    tab = pd.read_csv(pre/f'out_gene_rankings_{d}_test.csv',sep=r'\s+',names=['node','NIAPU','label']).set_index('node',verify_integrity=True)
    full = pd.read_csv(pre/f'out_gene_rankings_{d}.csv',sep=r'\s+',names=['node','score','label'])
    tab['CpG_ID'] = tab.index.str.split('_').str[0]
    seeds = set(full.loc[full.label.eq(1),'node'].str.split('_').str[0])
    nodes = pd.read_csv(pre/f'out_genes_{d}.csv',sep=r'\s+',header=None,index_col=0)[1]
    paths = sorted((g/'runs').glob(f'run*/generated/models/all_class_pred_probs_{d}_PNA.pt'))
    if not paths:
        paths = [g/f'models/all_class_pred_probs_{d}_PNA.pt']
    runs = []
    for path in paths:
        key = path.parents[2].name if len(paths)>1 else 'snapshot'
        runs.append(key)
        def load(stem):
            with torch.serialization.safe_globals([np.core.multiarray._reconstruct,np.ndarray,np.dtype,np.core.multiarray.scalar,
                    type(np.dtype('float32')),type(np.dtype('int64'))]):
                return np.asarray(torch.load(path.with_name(f'{stem}_{d}_PNA.pt'),weights_only=True,map_location='cpu'))
        names = nodes.loc[load('test_ids')].to_numpy()
        if len(set(names))!=len(names) or set(names)!=set(tab.index):
            raise ValueError(f'{path} test split mismatch')
        prob = load('all_class_pred_probs')
        np.testing.assert_array_equal(load('true_labels')+1,tab.loc[names,'label'])
        np.testing.assert_array_equal(load('pred_labels'),prob.argmax(1))
        np.testing.assert_allclose(prob.sum(1),1,atol=1e-6)
        tab.loc[names,key] = prob[:,1]
        tab.loc[names,key+'_LP'] = np.where(prob.argmax(1)==1,prob[:,1],np.nan)
    tab['PNA'] = tab[runs].mean(axis=1)
    tab['PNA_LP'] = tab[[r+'_LP' for r in runs]].max(axis=1)
    tab['NIAPU_LP'] = tab.NIAPU.where(tab.label.eq(2))
    write(tab.reset_index(),out/'data/test_scores.tsv')
    scores = tab.groupby('CpG_ID')[['NIAPU','PNA','NIAPU_LP','PNA_LP']].max()
    scores['seed'] = scores.index.isin(seeds)
    return scores,seeds,len(paths)


def expression(d,ids):
    root,ds,g,out = layout(d)
    base = g/'.accumulate_cache/expression/methylation_expression'
    if d=='bc':
        ann = external_evaluation_root(root)/'raw/GPL13534_probe_annotation.tsv'
        src = base/'direction_concordance/data/all_genes_blocked_limma.tsv'
        canonical = lambda name: {'C7orf20':'GET4'}.get(name,name)
    else:
        ann = root/'raw/GPL13534_probe_annotation.tsv'
        src = base/'cross_cohort_comparison/data/all_genes_center_adjusted_limma.tsv'
        canonical = symbol_mapper(src.parent.parent/'source/HGNC_complete_set.tsv')
    genes = pd.read_table(ann,dtype=str).set_index('ID').UCSC_RefGene_Name
    links = genes.reindex(sorted(ids)).dropna().str.split(';').explode().rename('annotation').rename_axis('CpG_ID').reset_index().drop_duplicates()
    links['gene'] = links.annotation.map(canonical)
    de = pd.read_table(src)[['gene','logFC','P.Value','adj.P.Val']]
    links = links.merge(de,on='gene',how='left',validate='many_to_one')
    links['significant'] = links['P.Value'].lt(.01)&links['adj.P.Val'].lt(.01)
    write(links,out/'data/expression_genes.tsv')
    return set(links.dropna(subset=['logFC']).CpG_ID),set(links.loc[links.significant,'CpG_ID'])


def matrix(g,name,stats,ids):
    cache = g/'.accumulate_cache/ewas'/name
    m = pd.read_table(cache/'meta.tsv')
    a = np.memmap(cache/'beta.bin',dtype='float64',mode='r',shape=(len(stats),len(m)))
    positions = stats.index.get_indexer(ids)
    assert min(positions)>=0
    return pd.DataFrame(a[positions].T,index=m.sample_id,columns=ids),m.label.to_numpy()


def rank(frame,method,lp=False):
    if method=='Absolute Δβ':
        return frame.delta.abs().sort_values(ascending=False,kind='stable')
    if method=='Limma':
        return frame.sort_values(['FDR','p','CpG_ID']).FDR
    return frame[method+('_LP' if lp else '')].dropna().sort_values(ascending=False,kind='stable')


def analyze(d):
    root,ds,g,out = layout(d)
    data = out/'data'
    scores,seeds,nruns = graph(d)
    original,valid = [pd.read_table(data/f'{n}_statistics.tsv.gz',index_col=0) for n in ('original','validation')]
    extfile = next((g/'evaluation/run1').glob('external_differential_methylation_universe_PNA*.tsv'))
    ext = pd.read_table(extfile,index_col=0).rename(columns={f'Delta_beta_{d.upper()}_minus_healthy':'ext_delta'})
    t = original[['delta','FDR','p']].join(scores).sort_index()
    t['seed'] = t.index.isin(seeds)
    t['external_testable'] = ext.External_testable.reindex(t.index,fill_value=False)
    t['validation_available'] = t.index.isin(valid.index)
    t['external_hit'] = (ext.ext_delta.abs().ge(.3)&ext.External_p_value.lt(.01)&ext.External_FDR.lt(.01)&
                         (ext.ext_delta*t.delta).gt(0)).reindex(t.index,fill_value=False)
    t['validation_delta'] = valid.delta
    t['validation_FDR'] = valid.FDR
    t['validation_p'] = valid.p
    t['same_sign'] = (t.validation_delta*t.delta).gt(0)
    t['replicated'] = t.same_sign & t.validation_delta.abs().ge(.3) & t.validation_FDR.lt(.01) & t.validation_p.lt(.01)
    t['external_delta'] = ext.ext_delta
    t['external_p'] = ext.External_p_value
    t['external_FDR'] = ext.External_FDR
    graph_mask = t.PNA.notna() & t.NIAPU.notna()
    primary = graph_mask & ~t.seed & t.validation_available
    scopes = {'nonseed':t[primary], 'array':t[t.validation_available],
              'external':t[graph_mask & ~t.seed & t.external_testable],
              'LP':t[primary]}
    write(pd.DataFrame(dict(CpG_ID=t.index,original_delta=t.delta,original_p=t.p,original_FDR=t.FDR,
          seed=t.seed,available_validation=t.validation_available,test_graph=graph_mask,
          abs_rank=t.delta.abs().rank(ascending=False,method='first'),limma_rank=t.p.rank(method='first'))).reset_index(drop=True),data/'array_coverage.tsv.gz')
    ranked,lists = [],{}
    for scope,frame in scopes.items():
        scoreset = {m:rank(frame,m,scope=='LP') for m in METHODS}
        limit = min(max(KLIST),min(map(len,scoreset.values())))
        for m,v in scoreset.items():
            f = frame.loc[v.index[:limit]].copy()
            f['method'],f['scope'],f['score'],f['K'] = m,scope,v.iloc[:limit],np.arange(1,len(f)+1)
            f['eligible'] = len(v)
            f['hits'] = f['external_hit' if scope=='external' else 'replicated'].cumsum()
            ranked.append(f.reset_index())
            for k in KLIST:
                if k<=limit:
                    lists[scope,m,k] = list(f.index[:k])
    ranks = pd.concat(ranked,ignore_index=True)
    write(ranks,data/'rankings.tsv')
    write(t.loc[graph_mask].reset_index(),data/"graph_universe.tsv")
    ids = sorted(set(ranks.loc[ranks.scope.ne('external'),'CpG_ID']))
    measured,sig = expression(d,ids)
    x,y = matrix(g,'original',original,ids)
    z,w = matrix(g,'validation',valid,ids)
    if set(x.index.str.replace(r'^.*_GSM','GSM',regex=True)) & set(sources(d,True)[1].index):
        raise ValueError('Sample accession overlap')
    if set(map(tuple,x.to_numpy())) & set(map(tuple,z.to_numpy())):
        raise ValueError('Duplicate methylation profiles')
    rows,preds,overlaps,exclusive = [],[],[],[]
    for (scope,m,k),sites in lists.items():
        f = t.loc[sites]
        hit = 'external_hit' if scope=='external' else 'replicated'
        a = set(sites)
        others = set().union(*(set(lists[scope,b,k]) for b in METHODS if b!=m))
        only = a-others
        row = dict(scope=scope,method=m,K=k,hits=int(f[hit].sum()),fraction=f[hit].mean(),
                   exclusive=len(only),exclusive_hits=int(f.loc[sorted(only),hit].sum()),seed_count=int(f.seed.sum()))
        for site in sorted(only):
            exclusive.append(dict(scope=scope,K=k,method=m,CpG_ID=site,hit=t.at[site,hit]))
        for b in METHODS:
            other = set(lists[scope,b,k])
            overlaps.append(dict(scope=scope,K=k,method=m,other=b,shared=len(a&other),
                                 proportion=len(a&other)/k,jaccard=len(a&other)/len(a|other),
                                 shared_hits=int(t.loc[sorted(a&other),hit].sum())))
        if scope!='external':
            fit = make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(x[sites],y)
            prob = fit.predict_proba(z[sites])[:,1]
            precision,recall,_ = precision_recall_curve(w,prob)
            row.update(mean_abs_delta=f.validation_delta.abs().mean(),direction=f.same_sign.mean(),
                       expression_tested=len(a&measured),expression_hits=len(a&sig),expression_fraction=len(a&sig)/k,
                       AUROC=roc_auc_score(w,prob),AUPRC=auc(recall,precision),AP=average_precision_score(w,prob),
                       accuracy=np.mean((prob>=.5)==w),sensitivity=np.mean(prob[w==1]>=.5),specificity=np.mean(prob[w==0]<.5))
            preds.append(pd.DataFrame(dict(scope=scope,method=m,K=k,sample=z.index,label=w,probability=prob)))
        else:
            row.update(mean_abs_delta=f.external_delta.abs().mean(),direction=(f.external_delta*f.delta>0).mean())
        rows.append(row)
    summary = pd.DataFrame(rows)
    overlap = pd.DataFrame(overlaps)
    write(summary,data/'performance.tsv')
    write(overlap,data/'overlap.tsv')
    write(pd.DataFrame(exclusive),data/'exclusive.tsv')
    write(pd.concat(preds),data/'predictions.tsv')
    info = dict(original=len(t),validation=len(valid),array_shared=int(t.validation_available.sum()),
                graph_test=int(graph_mask.sum()),seeds_test=int((graph_mask&t.seed).sum()),nonseed=int(primary.sum()),
                external=len(scopes['external']),pna_snapshots=nruns,train_samples=len(y),validation_units=len(w),
                validation_cases=int(w.sum()),profile_columns=len(ids))
    (data/'coverage.json').write_text(json.dumps(info,indent=2))
    print(d,info,flush=True)
    return ranks,summary,overlap,info


def save(fig,out,name):
    for fmt in ['pdf','png']:
        fig.savefig(out/'plots'/f'{name}.{fmt}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def heat(ax,values,labels,title,columns=METHODS,scale=1):
    ax.imshow(values,cmap='Blues',vmin=0,vmax=scale,aspect='auto')
    ax.set_xticks(range(len(columns)),columns)
    ax.set_yticks(range(4),METHODS)
    ax.tick_params(length=0,pad=7)
    for (i,j),v in np.ndenumerate(values):
        ax.text(j,i,labels[i][j],ha='center',va='center',color='white' if v>.58*scale else '#122835',fontsize=10)
    ax.set_title(title,pad=13,fontsize=12)


def plots(d,ranks,summary,overlap,info):
    root,ds,g,out = layout(d)
    disease,series,expression_name = NAMES[d]
    names = {'nonseed':'Shared non-seed test sites','array':'Array versus graph coverage',
             'LP':'Graph methods restricted to LP calls','external':'Earlier external cohort comparison'}
    for scopes,stem in [(['nonseed','array'],'cumulative_discovery'),(['LP','external'],'sensitivity_discovery')]:
        fig,axes = plt.subplots(1,2,figsize=(13,5.5))
        for ax,s in zip(axes,scopes):
            sub = ranks[ranks.scope.eq(s)]
            for m,color in zip(METHODS,COLORS):
                f = sub[sub.method.eq(m)]
                ax.step(np.r_[0,f.K],np.r_[0,f.hits],where='post',color=color,lw=2.1,label=m)
            ax.set(title=names[s],xlabel='Highest-ranked unique CpGs selected (K)',ylabel='Stringent hits',
                   xlim=(0,sub.K.max()),xticks=[0]+[k for k in KLIST if k<=sub.K.max()])
            ax.set_ylim(bottom=0)
            ax.grid(axis='y',alpha=.25)
        fig.suptitle(f'{disease}  |  Cumulative discovery',fontsize=17)
        fig.text(.5,.9, f'{series}  •  Different eligible pools in the right panel' if stem=='cumulative_discovery'
                 else f'Left: {series}    •    Right: earlier external cohorts, all non-seed test scores',ha='center')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
        fig.tight_layout(rect=(0,.08,1,.88))
        save(fig,out,stem)
    part = overlap.query('scope=="nonseed" and K==100')
    fig,axes = plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    for ax,field,title in zip(axes,['proportion','jaccard'],['Shared sites and fraction of each list','Jaccard similarity']):
        values = part.pivot(index='method',columns='other',values=field).loc[METHODS,METHODS].to_numpy()
        labels = [[f'{round(v*100)}\n({v:.0%})' if field=='proportion' else f'{v:.3f}' for v in row] for row in values]
        heat(ax,values,labels,title)
    fig.suptitle(f'{disease}  |  Top 100 non-seed test CpGs',fontsize=17)
    save(fig,out,'pairwise_overlap')
    signatures = []
    for (scope,k),f in summary.groupby(['scope','K']):
        subset = ranks[(ranks.scope==scope)&(ranks.K<=k)]
        membership = pd.crosstab(subset.CpG_ID,subset.method)[METHODS]
        for bits,sites in membership.groupby(METHODS):
            signatures.append(dict(scope=scope,K=k,**dict(zip(METHODS,bits)),count=len(sites),
                                   fraction_of_union=len(sites)/len(membership),CpGs=';'.join(sites.index)))
    signatures = pd.DataFrame(signatures)
    write(signatures,out/'data/exact_intersections.tsv')
    combos = signatures.query('scope=="nonseed" and K==100').sort_values('count',ascending=False)
    fig,(ax,grid) = plt.subplots(2,1,sharex=True,figsize=(11,6),gridspec_kw={'height_ratios':[2,1]},layout='constrained')
    idx = np.arange(len(combos))
    bars = ax.bar(idx,combos['count'],color='#275677')
    ax.bar_label(bars,labels=[f'{v}\n{p:.1%}' for v,p in zip(combos['count'],combos.fraction_of_union)],padding=3)
    ax.set_ylim(0,combos['count'].max()*1.25)
    ax.set_ylabel('Unique CpGs')
    ax.set_title(f'{disease}  |  Exact intersections of top-100 lists',fontsize=16)
    for j,bits in enumerate(combos[METHODS].to_numpy()):
        marks = np.flatnonzero(bits)
        grid.plot([j,j],[min(marks),max(marks)],color='#354450',zorder=1)
        grid.scatter([j]*4,range(4),s=85,c=np.where(bits,COLORS,'#dbe2e8'),zorder=2)
    grid.set_yticks(range(4),METHODS)
    grid.invert_yaxis()
    grid.set_xticks([])
    grid.set_xlabel(f'Each column is exclusive. Percentages use all {combos["count"].sum()} distinct CpGs in the union.')
    save(fig,out,'candidate_overlap_upset')
    main = summary[summary.scope.eq('nonseed')]
    for fields,tt,stem in [
        (['mean_abs_delta','direction','fraction','expression_fraction'],
         ['Mean absolute validation Δβ','Concordant nonzero direction','Stringent validation hits',f'{expression_name} expression support'],'validation_support'),
        (['AUROC','AUPRC','sensitivity','specificity'],['AUROC','AUPRC','Sensitivity','Specificity'],'independent_classification')]:
        fig,axes = plt.subplots(2,2,figsize=(14,8),layout='constrained')
        for field,title,ax in zip(fields,tt,axes.flat):
            wide = main.pivot(index='method',columns='K',values=field).loc[METHODS]
            values = wide.to_numpy()
            labels = [[f'{v:.3f}' if field not in ['direction','fraction','expression_fraction'] else f'{v:.1%}' for v in row] for row in values]
            heat(ax,values,labels,title,[f'K={k}' for k in wide.columns],max(.01,values.max()) if field in ['mean_abs_delta','fraction'] else 1)
        fig.suptitle(f'{disease}  |  {series}  •  Shared non-seed test sites',fontsize=17)
        save(fig,out,stem)
    fig,axes = plt.subplots(1,4,figsize=(14,4.7),sharex=True,sharey=True)
    part = ranks[(ranks.scope=='nonseed')&(ranks.K<=100)]
    for ax,m,c in zip(axes,METHODS,COLORS):
        f = part[(part.method==m)&~part.CpG_ID.isin(part.loc[part.method!=m,'CpG_ID'])]
        ax.axhline(0,color='#bdc9ce',lw=1)
        ax.axvline(0,color='#bdc9ce',lw=1)
        for h in [-.3,.3]:
            ax.axhline(h,ls='--',color='#828f97',lw=.8)
        ax.scatter(f.delta,f.validation_delta,c=c,s=28,alpha=.72)
        selected = f[f.replicated]
        ax.scatter(selected.delta,selected.validation_delta,s=85,facecolors='none',edgecolors='black')
        ax.set_title(f'{m}\n{len(selected)} of {len(f)} pass')
        ax.set_xlabel('Original Δβ')
    axes[0].set_ylabel(f'{series} Δβ')
    fig.suptitle(f'{disease}  |  Sites exclusive to one top-100 list  •  Circles highlight stringent hits',fontsize=15)
    fig.tight_layout()
    save(fig,out,'exclusive_candidate_delta_beta')


def render(d):
    _,_,_,out = layout(d)
    data = out/'data'
    info = json.loads((data/'coverage.json').read_text())
    ranks,summary,overlap = [pd.read_table(data/(f+'.tsv')) for f in ('rankings','performance','overlap')]
    with plt.rc_context({'axes.spines.top':False,'axes.spines.right':False,'font.size':10}):
        plots(d,ranks,summary,overlap,info)
    print(out)


def report(d):
    import pymupdf
    _,_,_,out = layout(d)
    folder = out/'data'
    summary = pd.read_table(folder/'performance.tsv')
    overlap = pd.read_table(folder/'overlap.tsv')
    info = json.loads((folder/'coverage.json').read_text())
    disease,series,expression_name = NAMES[d]
    strategy = ('BC uses mean LP probability per node across five saved runs. GSE66695 and GSE52865 samples sharing title IDs are blocked in limma as a precaution. Title IDs are inferred and cannot verify donor identity. Classification metrics count samples. GSE52865 controls are morphologically normal breast samples.'
                if d=='bc' else (f"AML uses mean LP probabilities from {info['pna_snapshots']} archived PNA runs. " if info['pna_snapshots']>1 else "AML uses one saved PNA probability snapshot. ") + 'Original case status is confounded with study. GSE63409 averages 74 specimens by donor before testing and classification. Only five validation donors are controls.')
    lines = [f'# {disease} | Conventional EWAS and graph prioritisation','',
             f'The primary comparison ranks {info["nonseed"]:,} shared non-seed test CpGs and evaluates them in {series} ({info["validation_cases"]} cases among {info["validation_units"]} validation units).',
             '', '## Stringent validation hits', '',
             'A hit requires absolute validation Δβ ≥ 0.30, validation limma P < 0.01, array-wide BH FDR < 0.01 and agreement in nonzero direction with the original cohort.','',
             '| K | Absolute Δβ | Limma | NIAPU | PNA |','|---:|---:|---:|---:|---:|']
    for k,t in summary[summary.scope.eq('nonseed')].groupby('K'):
        lines.append('| '+str(k)+' | '+' | '.join(f'{a} ({a/k:.1%})' for a in t.set_index('method').loc[METHODS,'hits'])+' |')
    lines += ['', '## Top 100 overlaps', '', '| Methods | Shared | Each list | Jaccard |','|---|---:|---:|---:|']
    for r in overlap.query('scope=="nonseed" and K==100').itertuples():
        if METHODS.index(r.method)<METHODS.index(r.other):
            lines.append(f'| {r.method} and {r.other} | {r.shared} | {r.proportion:.0%} | {r.jaccard:.3f} |')
    lines += ['', 'Pairwise overlap divides the intersection by K. Jaccard divides by the pairwise union. The UpSet plot shows disjoint combinations divided by the union of all four top-100 lists.',
              '', '## Top 100 classification and expression', '',
              '| Method | AUROC | AUPRC | Accuracy | Sensitivity | Specificity | Expression hits |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in summary.query('scope=="nonseed" and K==100').itertuples():
        lines.append(f'| {r.method} | {r.AUROC:.3f} | {r.AUPRC:.3f} | {r.accuracy:.1%} | {r.sensitivity:.1%} | {r.specificity:.1%} | {int(r.expression_hits)}/100 |')
    lines += ['', '## Eligibility and methods','',
              f'Original array coverage includes {info["original"]:,} complete cg probes. Of these, {info["array_shared"]:,} have validation coverage. Graph scores cover {info["graph_test"]:,} unique test CpGs before excluding {info["seeds_test"]} known seed sites and requiring validation coverage.',
              '', 'Absolute Δβ ranks original case minus control beta differences by magnitude. Limma ranks ascending original BH FDR, then raw P. Models use M-values with beta clipped to [0.000001, 0.999999], case status and an intercept. Block correlation, where applicable, is estimated from the first 5,000 complete probes. Empirical Bayes moderation and BH use all complete cg probes in each cohort. Welch tests are exported as unblocked sensitivity statistics.',
              '', 'NIAPU ranks descending raw test scores. PNA ranks descending class-2 probability. Multiple nodes collapse by maximum per CpG. CpG ID breaks ties. No validation outcomes are used to choose the top K. Validation coverage is required before ranking.',
              '',strategy,'',
              'The array scope allows each method its own available coverage including seeds. This descriptive comparison is affected by differing feature pools and seed selection. The LP scope restricts graph methods to LP calls and uses maximum qualifying PNA probability. The external scope reproduces the earlier comparison on externally testable non-seed graph sites using existing Welch tests and genome-wide FDR. Its case and control studies differ. It is separate from the primary validation.',
              '',f'Each panel trains a fixed L2 logistic regression with training-only standardisation on {info["train_samples"]} original samples. The threshold is 0.5. AUPRC uses trapezoidal integration. No imputation, tuning, calibration or fitting of classifiers on validation outcomes was performed. {expression_name} support requires at least one linked gene with P and genome-wide FDR below 0.01. Untested sites count in the panel denominator.',
              '', 'These public retrospective cohorts were previously examined. Absence of matching accessions or exact selected profiles cannot establish complete donor independence. High AUROC can coexist with poor threshold performance and few replicated CpGs. This analysis does not provide prospective clinical validation.',
              '', '## Reproduction', '', 'Run from the repository root in the project environment.','',
              '```bash',f'python -m post_evaluation_support.ewas_benchmark --disease {d}','```',
              '', 'Use `--plots-only` to redraw saved results. The data folder contains panel membership, per-sample probabilities, exact intersections, test scores, original and validation EWAS results and aggregated metrics.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with pymupdf.open() as pdf:
        for stem in ['cumulative_discovery','candidate_overlap_upset','pairwise_overlap','validation_support',
                     'independent_classification','exclusive_candidate_delta_beta','sensitivity_discovery']:
            with pymupdf.open(out/'plots'/f'{stem}.pdf') as page:
                pdf.insert_pdf(page)
        pdf.save(out/'benchmark_figures.pdf',garbage=4,deflate=True)
