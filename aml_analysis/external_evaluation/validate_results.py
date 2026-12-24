"""Cross-check GSE124413 beta summaries, sample membership and genome-wide inference."""
import json
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control,ttest_ind
from gse124413 import BASE,RESULTS,SERIES,read_beta
from replication_metrics import EXTERNAL

def main():
    stats=pd.read_table(RESULTS/'shared_cpg_statistics.tsv').set_index('CpG_ID',verify_integrity=True)
    ids=stats.index[::997]
    x,meta=read_beta(BASE/'raw',ids)
    assert meta.label.value_counts().to_dict()=={1:459,0:41}
    for label,prefix in enumerate(['Healthy','AML']):
        b=x.loc[meta.label==label]
        for field,v in [('n',b.count()),('mean_beta',b.mean()),('SD',b.std())]:
            np.testing.assert_allclose(v,stats.loc[ids,f'{prefix}_{SERIES}_{field}'],atol=1e-10)
    p=ttest_ind(x.loc[meta.label==1],x.loc[meta.label==0],equal_var=False,nan_policy='omit').pvalue
    np.testing.assert_allclose(p,stats.loc[ids,'External_p_value'],atol=1e-12)
    q=false_discovery_control(stats.External_p_value.fillna(1).to_numpy())
    valid=stats.External_testable
    np.testing.assert_allclose(q[valid],stats.loc[valid,'External_FDR'],atol=1e-10)
    np.testing.assert_allclose(stats[EXTERNAL],stats.AML_GSE124413_mean_beta-stats.Healthy_GSE124413_mean_beta,atol=1e-10)
    report=dict(series=SERIES,sites=len(stats),sampled_sites=len(ids),samples=len(meta))
    (RESULTS/'validation_report.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
