"""Rebuild AML outputs by analysis, with GSE124413 screening and GSE63409 CV."""
import argparse
import os
from pathlib import Path
from switched import ROOT, downstream_configs, completed_runs, tables, training, consensus
import gse124413


def report(config, runs, output):
    from validate_gse124413 import run
    from gse124413_context import render_context
    import pandas as pd
    panel = consensus(output, output.parent, runs, 'AML')
    run(config, offline=True)
    screen = pd.read_table(output/'consensus_delta_beta/data/screen.tsv')
    if set(panel.CpG_ID) != set(screen.CpG_ID):
        raise ValueError("Screen does not match the five-run consensus")
    render_context(output, 'GSE124413', offline=True, replot=True)


def comparisons(output):
    from epic_report import compare, extra, bundle
    compare(output)
    extra(output)
    bundle(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True, type=Path)
    parser.add_argument('stage', choices=['training','tables','report','classify','comparisons','all'])
    args = parser.parse_args()
    folder = args.folder.resolve()
    os.chdir(ROOT/'train_gnn')
    config, = downstream_configs(folder/'config.yaml')
    runs = completed_runs(folder)
    if [r.name for r in runs] != [f'run{i}' for i in range(1,6)]:
        raise ValueError('Expected five discovery archives')
    output = folder/'generated'
    if args.stage in ('training','all'):
        training(config,runs,output)
    if args.stage in ('tables','all'):
        tables(config,runs,output,reference=gse124413)
    if args.stage in ('report','all'):
        report(config,runs,output)
    if args.stage in ('classify','all'):
        from independent_classification import run
        run(config,offline=True)
    if args.stage in ('comparisons','all'):
        comparisons(output)


if __name__ == '__main__':
    main()
