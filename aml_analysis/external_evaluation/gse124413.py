"""GSE124413 EPIC reference, aligned by GEO subject identifier."""

import csv, gzip, shutil, tempfile, urllib.request
from pathlib import Path
import pandas as pd
import numpy as np

if __package__:
    from .replication_metrics import EXTERNAL, external_inference
else:
    from replication_metrics import EXTERNAL, external_inference

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
MATRIX = "GSE124413_matrix_processed.csv.gz"
METADATA = "GSE124413_series_matrix.txt.gz"
FILES = {MATRIX: "suppl/", METADATA: "matrix/"}
SERIES = "GSE124413"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE124nnn/GSE124413/"


def metadata(path):
    with gzip.open(path, "rt") as stream:
        fields = {
            r[0]: r[1:]
            for r in csv.reader(stream, delimiter="\t")
            if r
            and (
                r[0]
                in {
                    "!Sample_title",
                    "!Sample_geo_accession",
                    "!Sample_source_name_ch1",
                    "!Sample_platform_id",
                }
                or r[0] == "!Sample_characteristics_ch1"
                and r[1].startswith("group:")
            )
        }
    if set(fields["!Sample_platform_id"]) != {"GPL23976"}:
        raise ValueError("Expected EPIC")
    meta = pd.DataFrame(
        dict(
            subject=[s.split()[-1] for s in fields["!Sample_title"]],
            source=fields["!Sample_source_name_ch1"],
            series=SERIES,
        ),
        index=pd.Index(fields["!Sample_geo_accession"], name="sample_id"),
    )
    meta["label"] = meta.source.map({"AML, pre-treatment": 1, "Bone marrow, normal": 0})
    if (
        not meta.index.is_unique
        or not meta.subject.is_unique
        or meta.label.value_counts().to_dict() != {1: 459, 0: 41}
        or meta.label.map({1: "group: tumor", 0: "group: normal"}).tolist()
        != fields["!Sample_characteristics_ch1"]
    ):
        raise ValueError("Unexpected GEO sample groups")
    return meta


def cohort(path, meta, wanted, *, full=False, store=None):
    cols = [s + "_beta" for s in meta.subject]
    with gzip.open(path, "rt") as f:
        header = next(csv.reader(f))
    if sorted(c for c in header if c.endswith("_beta")) != sorted(cols):
        raise ValueError("Processed matrix and GEO subjects differ")
    summaries = []
    observed = []
    reader = pd.read_csv(
        path,
        index_col=0,
        usecols=[0] + [i for i, c in enumerate(header) if c.endswith("_beta")],
        chunksize=10000,
    )
    for i, chunk in enumerate(reader):
        chunk = chunk.loc[chunk.index.str.startswith("cg"), cols]
        chunk.columns = meta.index
        if chunk.min().min() < 0 or chunk.max().max() > 1:
            raise ValueError("Invalid beta values")
        if store is not None:
            chunk.to_numpy(dtype="<f8").tofile(store)
        observed.append(chunk.loc[chunk.index.isin(wanted)])
        stats = pd.DataFrame(index=chunk.index.rename("CpG_ID"))
        for label, name in enumerate(["Healthy", "AML"]):
            x = chunk.loc[:, meta.label.eq(label)]
            prefix = f"{name}_{SERIES}"
            stats[prefix + "_mean_beta"] = x.mean(axis=1)
            stats[prefix + "_SD"] = x.std(axis=1)
            stats[prefix + "_n"] = x.count(axis=1)
        summaries.append(stats)
        if i % 10 == 0:
            print("Processed rows", (i + 1) * 10000, flush=True)
    stats = pd.concat(summaries)
    if len(stats) < 800000:
        raise ValueError("Incomplete EPIC matrix")
    stats[EXTERNAL] = stats.AML_GSE124413_mean_beta - stats.Healthy_GSE124413_mean_beta
    reference = external_inference(stats.reset_index(), SERIES)
    print("EPIC CpG universe", len(reference))
    return pd.concat(observed).T, reference if full else reference.loc[reference.CpG_ID.isin(wanted)]


def download(raw, force=False, offline=False):
    raw.mkdir(exist_ok=True, parents=True)
    for name, folder in FILES.items():
        path = raw / name
        if not path.exists() or force:
            if offline:
                raise FileNotFoundError(f"Offline mode requires {path}")
            print(f"Downloading {name}", flush=True)
            with tempfile.TemporaryDirectory(dir=raw) as tmp:
                part = Path(tmp) / name
                with (
                    urllib.request.urlopen(URL + folder + name, timeout=180) as src,
                    part.open("wb") as out,
                ):
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                with gzip.open(part, "rb") as src:
                    while src.read(1024 * 1024):
                        pass
                part.replace(path)

    meta = metadata(raw / METADATA)
    with gzip.open(raw / MATRIX, "rt") as f:
        header = next(csv.reader(f))
    if sorted(c for c in header if c.endswith("_beta")) != sorted(s + "_beta" for s in meta.subject):
        raise ValueError("EPIC subject identifiers do not match GEO")
    print(f"{SERIES}: verified 459 AML and 41 normal marrow samples", flush=True)


def read_beta(raw, wanted):
    meta = metadata(raw / METADATA)
    path = raw.parent / "results"
    index = pd.read_table(path / "shared_cpg_statistics.tsv", usecols=["CpG_ID"]).CpG_ID
    matrix = np.memmap(path / "GSE124413_beta.bin", mode="r", dtype="<f8", shape=(len(index), len(meta)))
    keep = index.isin(wanted)
    return pd.DataFrame(matrix[keep].T, index=meta.index, columns=index[keep]), meta


def ensure_reference(offline=False):
    """Prepare the reference once before starting any archived comparison workers."""
    import json
    import subprocess
    import sys
    import fcntl

    raw = BASE / "raw"
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / ".reference.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        download(raw, offline=offline)
        report = RESULTS / "analysis_report.json"
        tables = [
            RESULTS / name
            for name in (
                "GSE124413_beta.bin",
                "validation_report.json",
                "shared_cpg_statistics.tsv",
                "cpg_gene_beta_comparison.tsv",
            )
        ]
        annotation = BASE.parent / "raw/GPL13534_probe_annotation.tsv"
        inputs = [Path(__file__), *(raw / name for name in FILES), BASE / "evaluate_datasets.py"]
        if annotation.exists():
            inputs.append(annotation)
        if report.exists() and all(t.is_file() and t.stat().st_size for t in tables):
            cohort = json.loads(report.read_text()).get("datasets", {}).get(SERIES, {})
            if cohort.get("samples") == 500 and min(t.stat().st_mtime_ns for t in tables) >= max(
                t.stat().st_mtime_ns for t in inputs
            ):
                return
        for script in ("evaluate_datasets.py", "validate_results.py"):
            subprocess.run([sys.executable, str(BASE / script)], check=True)
