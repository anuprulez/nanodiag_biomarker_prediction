"""One 450K cohort. The diagnosis crosswalk comes from Supplementary Table 3
of https://doi.org/10.1186/s13148-021-01002-y (PMCID PMC7809812).
GEO alone combines MDS and secondary AML in the diagnosis field.
"""
import csv
import gzip
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request

BASE = Path(__file__).resolve().parent
SERIES = 'GSE152710'
MAP = BASE / 'cohort_review/GSE152710_samples.tsv'
METADATA = SERIES + '_series_matrix.txt.gz'
MATRIX = SERIES + '_Matrix_processed.tsv.gz'
URL = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152710/'
FILES = {METADATA: 'matrix/', MATRIX: 'suppl/'}
RESULTS = BASE / 'results'
MISSING = {'', 'na', 'nan', 'null', 'n/a'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def samples(raw):
    with MAP.open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    with gzip.open(raw / METADATA, 'rt') as f:
        fields = {}
        for line in f:
            if line.startswith('!series_matrix_table_begin'):
                break
            if line.startswith('!Sample_'):
                key, *values = next(csv.reader([line], delimiter='\t'))
                fields.setdefault(key, []).append(values)
    ids = fields['!Sample_geo_accession'][0]
    if len(ids) != 166 or len(set(ids)) != len(ids):
        raise ValueError('Expected 166 distinct GSE152710 specimens')
    for key in ('GSM', 'beta_column'):
        if len(rows) != 35 or len({r[key] for r in rows}) != 35:
            raise ValueError('Expected 35 distinct mapped samples and beta columns')
    patients, controls = set(), set()
    for r in rows:
        i = ids.index(r['GSM'])
        name, patient = r['beta_column'], r['Table_S3_patient']
        case = r['group'] == 'secondary_AML'
        if case and patient.isdigit() and r['GEO_title'].endswith('_smp_' + patient):
            patients.add(patient)
        elif r['group'] == 'healthy' and not patient:
            controls.add(name)
        else:
            raise ValueError(f'Invalid Table S3 mapping: {r}')
        chars = [field[i] for field in fields['!Sample_characteristics_ch1']]
        if (fields['!Sample_platform_id'][0][i] != 'GPL13534'
                or fields['!Sample_title'][0][i] != r['GEO_title']
                or fields['!Sample_description'][0][i] != name
                or 'tissue: bone marrow aspirate' not in chars
                or 'time afer diagnosis: ' + ('DX' if case else 'CTR') not in chars):
            raise ValueError(f'GEO metadata mismatch for {name}')
        r.update(sample_id=r['GSM'], series=SERIES, label=int(case),
                 characteristics=' | '.join(chars))
    if len(patients) != 25 or controls != {f'{i}CTR' for i in range(1, 11)}:
        raise ValueError('Expected 25 distinct secondary AML patients and 10 donors')
    return sorted(rows, key=lambda r: r['label'])


def columns(header, records):
    names = header.rstrip('\r\n').split('\t')
    if names[0] != 'ID_REF' or len(names) != len(set(names)):
        raise ValueError('Invalid GSE152710 matrix header')
    selected = [r['beta_column'] for r in records]
    if not all(name + '_detect_pval' in names for name in selected):
        raise ValueError('Missing paired detection columns')
    return [names.index(name) for name in selected]


def beta_rows(raw, records, wanted=None):
    """Use only the 35 mapped beta columns. Preserve published missing values."""
    with gzip.open(raw / MATRIX, 'rt') as f:
        header = next(f)
        indices = columns(header, records)
        width = header.count('\t') + 1
        seen = set()
        for line in f:
            probe = line.partition('\t')[0]
            if not probe.startswith('cg') or (wanted is not None and probe not in wanted):
                continue
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != width or probe in seen:
                raise ValueError(f'Malformed or duplicate probe {probe}')
            seen.add(probe)
            values = []
            for i in indices:
                v = fields[i].strip()
                if v.lower() in MISSING:
                    values.append(None)
                else:
                    value = float(v)
                    if not 0 <= value <= 1:
                        raise ValueError(f'{probe}: invalid beta {v}')
                    values.append(value)
            yield probe, values


def download(raw, force=False, offline=False):
    raw.mkdir(exist_ok=True, parents=True)
    for name, folder in FILES.items():
        path = raw / name
        if not path.exists() or force:
            if offline:
                raise FileNotFoundError(f'Offline mode requires {path}')
            print(f'Downloading {name}', flush=True)
            with tempfile.TemporaryDirectory(dir=raw) as tmp:
                part = Path(tmp) / name
                with urllib.request.urlopen(URL + folder + name, timeout=180) as src, part.open('wb') as out:
                    shutil.copyfileobj(src, out, length=1024*1024)
                with gzip.open(part, 'rb') as src:
                    while src.read(1024*1024):
                        pass
                part.replace(path)
    records = samples(raw)
    with gzip.open(raw / MATRIX, 'rt') as src:
        columns(next(src), records)
    print(f'{SERIES}: verified 25 diagnostic secondary AML and 10 healthy marrow samples', flush=True)


def ensure_reference(offline=False):
    """Prepare the reference once before starting any archived comparison workers."""
    import json
    import subprocess
    import sys
    import fcntl

    raw = BASE / 'raw'
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / '.reference.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        download(raw, offline=offline)
        report = RESULTS / 'analysis_report.json'
        tables = [RESULTS / name for name in ('shared_cpg_statistics.tsv', 'cpg_gene_beta_comparison.tsv')]
        annotation = BASE.parent / 'raw/GPL13534_probe_annotation.tsv'
        inputs = [MAP, *(raw / name for name in FILES), BASE / 'evaluate_datasets.py']
        if annotation.exists():
            inputs.append(annotation)
        if report.exists() and all(t.is_file() and t.stat().st_size for t in tables):
            cohort = json.loads(report.read_text()).get('datasets', {}).get(SERIES, {})
            if (cohort.get('sample_map_sha256') == digest(MAP)
                    and min(t.stat().st_mtime_ns for t in tables) >= max(t.stat().st_mtime_ns for t in inputs)):
                return
        for script in ('evaluate_datasets.py', 'validate_results.py'):
            subprocess.run([sys.executable, str(BASE / script)], check=True)
