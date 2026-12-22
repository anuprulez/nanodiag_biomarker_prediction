"""Prioritisation only. Average sorted cell fractions within donor before testing."""

import csv
import gzip
from pathlib import Path
import pandas as pd
from replication_metrics import EXTERNAL, external_inference

BASE = Path(__file__).resolve().parent
SERIES = "GSE63409"
RESULTS = BASE / "results" / SERIES
SOURCE = BASE / "raw/GSE63409_series_matrix.txt.gz"


def ensure_reference(offline=True):
    RESULTS.mkdir(exist_ok=True, parents=True)
    stats_path = RESULTS / "shared_cpg_statistics.tsv"
    if stats_path.exists() and stats_path.stat().st_mtime > max(
        SOURCE.stat().st_mtime, Path(__file__).stat().st_mtime
    ):
        return
    with gzip.open(SOURCE, "rt") as stream:
        fields = {}
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!series_matrix_table_begin":
                break
            if row[0] == "!Sample_geo_accession":
                samples = row[1:]
            if row[0] == "!Sample_characteristics_ch1":
                fields[row[1].split(": ")[0]] = [v.split(": ", 1)[1] for v in row[1:]]
        meta = pd.DataFrame(
            dict(
                donor=fields["subject id"],
                status=fields["subject status"],
                series=SERIES,
            ),
            index=pd.Index(samples, name="sample_id"),
        )
        meta["label"] = meta.status.map({"AML": 1, "normal": 0})
        if (
            len(meta) != 74
            or not meta.index.is_unique
            or meta.label.isna().any()
            or meta.groupby("donor").label.nunique().max() != 1
        ):
            raise ValueError("Invalid GSE63409 donor assignments")
        donors = meta.groupby("donor").first().rename_axis("sample_id")
        if donors.label.value_counts().to_dict() != {1: 15, 0: 5}:
            raise ValueError("Expected 15 AML donors and five normal donors")
        raw = pd.read_csv(stream, sep="\t", index_col=0, na_values=["null", "NULL"])
    if raw.index[-1] != "!series_matrix_table_end" or list(raw) != samples:
        raise ValueError("Incomplete series matrix")
    raw = raw.iloc[:-1]
    if not raw.index.is_unique or raw.min().min() < 0 or raw.max().max() > 1:
        raise ValueError("Invalid beta matrix")
    beta = raw.T.groupby(meta.donor).mean().T
    beta.index.name = "CpG_ID"
    meta.to_csv(RESULTS / "specimens.tsv", sep="\t")
    donors.to_csv(RESULTS / "donors.tsv", sep="\t")
    beta.to_pickle(RESULTS / "donor_beta.pkl")
    frame = pd.DataFrame(index=beta.index)
    for label, group in enumerate(("Healthy", "AML")):
        x = beta.loc[:, donors.label.eq(label)]
        prefix = f"{group}_{SERIES}_"
        frame[prefix + "mean_beta"] = x.mean(axis=1)
        frame[prefix + "SD"] = x.std(axis=1)
        frame[prefix + "n"] = x.count(axis=1)
    frame[EXTERNAL] = frame.AML_GSE63409_mean_beta - frame.Healthy_GSE63409_mean_beta
    stats = external_inference(frame.reset_index(), SERIES)
    ann = pd.read_table(
        BASE.parent / "raw/GPL13534_probe_annotation.tsv",
        usecols=["ID", "UCSC_RefGene_Name"],
    )
    pairs = frame.join(ann.set_index("ID").UCSC_RefGene_Name.rename("Gene"))
    pairs.to_csv(RESULTS / "cpg_gene_beta_comparison.tsv", sep="\t")
    stats.to_csv(stats_path, sep="\t", index=False)
    print(len(stats), stats.External_testable.sum())


def read_beta(raw, wanted):
    beta = pd.read_pickle(RESULTS / "donor_beta.pkl")
    return beta.loc[beta.index.isin(wanted)].T, pd.read_table(
        RESULTS / "donors.tsv", index_col=0
    )


if __name__ == "__main__":
    ensure_reference()
