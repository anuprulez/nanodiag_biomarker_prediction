"""Reproducible retrospective EWAS and graph-score comparisons."""
from pathlib import Path
import argparse, gzip, subprocess
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from scipy.stats import false_discovery_control
from .expression_resources import rscript_path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = 'data_corr_0.33_knn_n_3000_n_neg_10000'
METHODS = ['Absolute Δβ','Limma','NIAPU','PNA']
KLIST = [25,50,100,150,188]


def write(t,path):
    t.to_csv(path,sep='\t',index=False)


def layout(d):
    root = ROOT/('breast_cancer_analysis' if d=='bc' else 'aml_analysis')
    dataset = root/FOLDER
    g = dataset/'generated'
    group = g/'ewas_vs_niapu_vs_pna'
    for folder in ['data','plots']:
        (group/folder).mkdir(exist_ok=True,parents=True)
    return root,dataset,g,group


def sources(d,validation):
    root,ds,g,out = layout(d)
    if validation:
        if d=='bc':
            src = g/'.accumulate_cache/independent/source/GSE52865_series_matrix.txt.gz'
            meta = pd.read_table(g/'independent_classification_gse52865/data/independent_sample_annotations.tsv')
            meta['block'] = meta.title.str.replace(r'^OAS_[NT]','',regex=True)
        else:
            src = root/'evaluation/independent_classification/GSE63409/source/GSE63409_series_matrix.txt.gz'
            meta = pd.read_table(g/'independent_classification_gse63409/data/sample_annotations.tsv')
            meta['block'] = meta.donor
    else:
        raw = root/'raw' if d=='bc' else root/'raw/harmonised'
        src = raw/('GSE66695_matrix_processed.txt.gz' if d=='bc' else 'combined_beta.tsv.gz')
        meta = pd.read_table(raw/'sample_metadata.tsv')
        meta['block'] = meta.sample_title.str.replace(r'-[TN]$','',regex=True) if d=='bc' else meta.sample_id
    return src,meta.set_index('sample_id')


def prepare(d,validation):
    root,ds,g,out = layout(d)
    name = 'validation' if validation else 'original'
    src,meta = sources(d,validation)
    cache = g/'.accumulate_cache/ewas'/name
    cache.mkdir(parents=True,exist_ok=True)
    binary = cache/'beta.bin'
    pieces = []
    with gzip.open(src,'rt') as f, binary.open('wb') as b:
        if validation:
            for line in f:
                if line.startswith('!series_matrix_table_begin'):
                    break
        samples = next(f).strip().replace('"','').split('\t')[1:]
        meta = meta.loc[samples,['label','block']]
        assert meta.index.is_unique and set(meta.label)=={0,1}
        write(meta.reset_index(),cache/'meta.tsv')
        case = meta.label.to_numpy()==1
        for t in pd.read_csv(f,sep='\t',names=['id',*samples],comment='!',na_values=['null','NULL'],
                             chunksize=5000,index_col=0):
            t = t.loc[t.index.str.match(r'^cg[0-9]+$')].dropna()
            if t.empty:
                continue
            if d=='aml' and validation:
                t = t.T.groupby(meta.block).mean().T
                case = meta.groupby('block').label.first().to_numpy()==1
            X = t.to_numpy(dtype=float)
            if X.min()<0 or X.max()>1:
                raise ValueError(f'Invalid beta values {X.min()} {X.max()}')
            X.tofile(b)
            a,c = X[:,case],X[:,~case]
            delta = a.mean(1)-c.mean(1)
            p = ttest_ind(a,c,axis=1,equal_var=False).pvalue
            pieces.append(pd.DataFrame(dict(CpG_ID=t.index,delta=delta,welch_p=p)))
    if d=='aml' and validation:
        meta = meta.groupby('block').label.first().reset_index()
        meta['sample_id'] = meta.block
        write(meta,cache/'meta.tsv')
    stats = pd.concat(pieces,ignore_index=True)
    assert stats.CpG_ID.is_unique
    stats['welch_FDR'] = false_discovery_control(stats.welch_p.fillna(1))
    write(stats,cache/'welch.tsv')
    fit(d,name)


def fit(d,name):
    _,_,g,out = layout(d)
    cache = g/'.accumulate_cache/ewas'/name
    path = cache/'fit.tsv'
    command = [rscript_path(),Path(__file__).with_name('ewas_fit.R'),cache/'meta.tsv',cache/'beta.bin',path]
    result = subprocess.run(command,check=True,stdout=subprocess.PIPE,text=True)
    print(d,name,result.stdout,flush=True)
    (out/'data'/f'{name}_fit.txt').write_text(result.stdout)
    stats = pd.read_table(cache/'welch.tsv')
    limma = pd.read_table(path)
    assert len(stats)==len(limma)
    write(pd.concat([stats,limma],axis=1),out/'data'/f'{name}_statistics.tsv.gz')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--disease',choices=['bc','aml','both'],default='both')
    parser.add_argument('--reuse-fits',action='store_true',help='Use after fitting unchanged matrices and sample metadata.')
    parser.add_argument('--plots-only',action='store_true',help='Rebuild plots and reports from saved tables.')
    args = parser.parse_args()
    from .ewas_results import analyze, render, report
    for d in (['bc','aml'] if args.disease=='both' else [args.disease]):
        if not args.plots_only:
            if not args.reuse_fits:
                for independent in (False,True):
                    prepare(d,independent)
            analyze(d)
        render(d)
        report(d)


if __name__=='__main__':
    main()
