"""Use the same EPIC inference universe in all AML reports."""
import pandas as pd
from gse124413 import RESULTS,ensure_reference

def reference(base):
    ensure_reference(offline=True)
    return pd.read_table(RESULTS/'shared_cpg_statistics.tsv')
