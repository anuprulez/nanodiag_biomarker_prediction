"""Export PNA-only external effects for the active GSE124413 reference."""
import argparse
from pathlib import Path
import pandas as pd
from replication_metrics import EXTERNAL, annotate_candidates

def export(base):
    t = pd.read_table(base/'consensus_delta_beta/data/aml_seeds_niapu_pna_top_k_GSE124413.tsv')
    pna = t.group.eq("PNA prioritised")
    sites = t[pna & ~t.CpG_ID.isin(t.loc[~pna,"CpG_ID"])].copy()
    for cutoff in (.10, .20, .30):
        sites[f"pass_{cutoff:.2f}"] = annotate_candidates(sites, cutoff, fdr_threshold=.01, p_value_threshold=.01).Meets_exploratory_criterion
    sites.sort_values(EXTERNAL,key=lambda x:x.abs(),ascending=False).to_csv(base/'consensus_delta_beta/data/pna_only_GSE124413.tsv',sep="\t",index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    export(parser.parse_args().folder/"generated/GSE124413")
