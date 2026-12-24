"""Reproducible training records and timestamped aggregation snapshots."""
from contextlib import contextmanager, nullcontext
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from threading import Thread


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def _utc_line(line):
    return utc().encode() + b' ' + line.rstrip(b'\n') + b'\n'


def write_utc_log(log, text):
    """Write an already captured message using the same format as streamed logs."""
    with Path(log).open('wb') as output:
        output.write(_utc_line(b'START'))
        for line in text.encode().splitlines():
            output.write(_utc_line(line))
        output.write(_utc_line(b'END'))


@contextmanager
def training_log(log, *, timestamp_only=False, append=False):
    """Capture subprocess output with UTC timestamps, including native messages."""
    log = Path(log)
    mode = 'ab' if append else 'wb'
    companion = nullcontext() if timestamp_only else log.with_suffix('.utc.log').open(mode)
    with companion as utc_copy, log.open(mode) as primary:
        reader, writer = os.pipe()
        errors = []

        def write(line):
            record = _utc_line(line)
            for output in (primary, utc_copy):
                if output is not None:
                    output.write(record)
                    output.flush()

        def capture():
            try:
                with os.fdopen(reader, 'rb') as stream:
                    write(b'START')
                    for line in stream:
                        write(line)
                    write(b'END')
            except Exception as exc:
                errors.append(exc)

        thread = Thread(target=capture)
        thread.start()
        try:
            with os.fdopen(writer, 'wb') as pipe:
                yield pipe
        finally:
            thread.join()
            if errors:
                raise errors[0]


def model_records(config, folder):
    import numpy as np
    import pandas as pd
    import torch
    from omegaconf import OmegaConf

    model = config.model_type
    data = Path(config.p_data)
    folder.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, folder/'effective.yaml', resolve=True)
    metrics = data/f'all_metrics_{model}.json'
    shutil.copy2(metrics, folder/'metrics.json')
    values = json.loads(metrics.read_text())
    kind = 'epoch'
    if model in ('XGBoost', 'CatBoost'):
        kind = 'boosting_round'
        history = values['boosting_history']
        train, valid = history['train'], history['validation']
    elif model in ('TabPFN', 'TabICL', 'TabICLv2'):
        kind = 'not_applicable_pretrained_inference'
        train = valid = []
    else:
        train, valid = values['tr_loss'], values['val_loss']
        if len(train) != values['completed_epochs']:
            raise ValueError(f'{model}: incomplete epoch history')
    if len(train) != len(valid) or (not train and not kind.startswith('not_applicable')):
        raise ValueError(f'{model}: missing training or validation losses')
    with (folder/'losses.tsv').open('w', newline='') as f:
        out = csv.writer(f, delimiter='\t')
        out.writerow(('step', 'training_loss', 'validation_loss'))
        for i, (tr, val) in enumerate(zip(train, valid), 1):
            out.writerow((i, tr, val))

    frame = pd.read_csv(data/f'all_test_predictions_{model}.tsv', sep='\t', float_precision='round_trip')

    def load(path):
        return np.asarray(torch.load(path, map_location='cpu', weights_only=False))

    probs = load(config.p_all_class_pred_probs).astype(float)
    if (probs.shape != (len(frame), 5) or not np.isfinite(probs).all()
            or np.any((probs < 0) | (probs > 1)) or not np.allclose(probs.sum(1), 1)
            or not np.array_equal(load(config.p_test_loader_ids).reshape(-1), frame.test_gene_ids)
            or not np.allclose(probs.max(1), frame.pred_probs)):
        raise ValueError(f'{model}: probabilities do not match test predictions')
    for i in range(5):
        frame[f'probability_{i+1}'] = probs[:,i]
    frame.to_csv(folder/'test_nodes.tsv', sep='\t', index=False)
    candidates = Path(config.p_pred_likely_pos)
    shutil.copy2(candidates, folder/'candidates.tsv')
    names = pd.read_csv(candidates, sep='\t')['test_gene_names']
    cpgs = names.str.split('_').str[0].drop_duplicates() if len(names) else names
    cpgs.to_csv(folder/'candidate_cpgs.tsv', index=False, header=['cpg'])
    checkpoint = Path(config.p_torch_model)
    if model in ('XGBoost', 'CatBoost', 'TabPFN', 'TabICL', 'TabICLv2'):
        checkpoint = checkpoint.with_suffix('.joblib')
    checkpoints = [checkpoint]
    if model in ('XGBoost', 'CatBoost'):
        checkpoints.append(checkpoint.with_suffix('.json' if model == 'XGBoost' else '.cbm'))
    write_json(folder/'record.json', dict(model=model, seed=int(config.SEED),
               graph_sampling_seed=int(config.graph_sampling_seed), loss_step=kind, steps=len(train),
               nodes=len(frame), unique_candidate_cpgs=len(cpgs),
               checkpoints={p.name:digest(p) for p in checkpoints}))


def seal_run(root, models):
    logs = root/'logs'
    files = [root/'config.yaml', root/'run.json', *sorted(logs.glob('*.log'))]
    records = {}
    for model in models:
        folder = logs/model
        record = json.loads((folder/'record.json').read_text())
        files.extend(sorted(folder.iterdir()))
        for name, expected in record['checkpoints'].items():
            matches = [p for p in (root/'generated').rglob(name) if digest(p) == expected]
            if len(matches) != 1:
                raise ValueError(f'Expected one matching checkpoint for {model}: {name}')
            files.append(matches[0])
        records[model] = record
    write_json(logs/'manifest.json', dict(archived_utc=utc(), models=records))
    files.append(logs/'manifest.json')
    checksums(root, files)


def checksums(root, files):
    with (root/'SHA256SUMS').open('w') as f:
        for p in sorted(files):
            f.write(f'{digest(p)}  {p.relative_to(root)}\n')


def inventory(root):
    return {p:(p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob('*') if p.is_file()}


def result_inventory(output):
    if output.name != 'generated':
        return inventory(output)
    excluded = {'runs', 'logs', 'models', 'optuna', 'evaluation', '.accumulate_cache',
                'aggregation_snapshots', 'reviewer_aggregations', 'pna_historical_replay', 'pna_multiseed_replay'}
    return {path:state for folder in output.iterdir()
            if folder.name not in excluded and folder.is_dir() and not folder.is_symlink()
            for path,state in inventory(folder).items()}


@contextmanager
def aggregation_snapshot(dataset, stage, runs, *, output=None):
    dataset = Path(dataset)
    if output is None:
        output = dataset/'generated' if dataset.parent.name in ('aml_analysis','breast_cancer_analysis') else dataset/'accumulated_results'
    before = result_inventory(output)
    started = utc()
    sources = {}
    for run in runs:
        inputs = [run/'SHA256SUMS', run/'run.json', *sorted((run/'generated').rglob('all_metrics_*.json'))]
        if run.parent.name == 'evaluation':
            inputs.extend(sorted(run.glob('*.tsv')))
        for p in inputs:
            if p.is_file():
                sources[str(p.relative_to(dataset))] = digest(p)
    yield
    changed = [p for p, stat in result_inventory(output).items() if before.get(p) != stat]
    if not changed:
        return
    parent = (dataset/'generated' if dataset.parent.name in ('aml_analysis', 'breast_cancer_analysis')
              else dataset)/'aggregation_snapshots'
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        root = Path(tmp)/'snapshot'
        for p in changed:
            dest = root/p.relative_to(output)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        write_json(root/'provenance.json', dict(stage=stage, started_utc=started,
                   finished_utc=utc(), source_sha256=sources))
        checksums(root, inventory(root))
        root.rename(parent/(started.replace(':','-')+'_'+stage))
