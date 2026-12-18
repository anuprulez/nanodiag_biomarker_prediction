"""Immutable snapshots of successful pipeline training invocations."""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from omegaconf import OmegaConf


def prepare_run_layout(dataset, *, include_results=False):
    """Keep live logs and archives under generated, with legacy relative links."""
    dataset = Path(dataset)
    generated = dataset/'generated'
    generated.mkdir(parents=True, exist_ok=True)
    names = ['logs', 'runs']
    if include_results:
        names.append('evaluation')
    for name in names:
        old, new = dataset/name, generated/name
        if new.is_symlink() or (new.exists() and not new.is_dir()):
            raise ValueError(f'Unexpected output path: {new}')
        if old.is_symlink():
            if old.resolve() != new.resolve():
                raise ValueError(f'Unexpected output link: {old}')
        elif old.exists():
            if not old.is_dir() or new.exists():
                raise FileExistsError(f'Cannot move {old} to {new} without a conflict')
            old.rename(new)
        new.mkdir(exist_ok=True)
        if not old.is_symlink():
            old.symlink_to(Path('generated')/name, target_is_directory=True)


def run_root(dataset):
    root = Path(dataset)/'generated'/'runs'
    return root if root.is_dir() else Path(dataset)/'runs'


def next_run_number(dataset):
    numbers = [int(p.name[3:]) for p in run_root(dataset).glob('run*')
               if re.fullmatch(r'run[1-9][0-9]*', p.name)]
    return max(numbers, default=0) + 1


TRAINING_BASE_SEED = 82
GRAPH_SAMPLING_SEED = 32


def set_training_seeds(config, number):
    if number < 1:
        raise ValueError('Training run number must be positive')
    # Index by archive number so retries and the training subprocess agree.
    config.training_base_seed = TRAINING_BASE_SEED
    config.graph_sampling_seed = GRAPH_SAMPLING_SEED
    config.SEED = training_seed_for_run(config, number, TRAINING_BASE_SEED)
    if 'model_overrides' not in config:
        config.model_overrides = {}
    overrides = config.model_overrides
    # Do not let tuned overrides reintroduce a different seed for one model.
    for settings in overrides.values():
        settings.graph_sampling_seed = config.graph_sampling_seed
        settings.SEED = config.SEED


def completed_runs(folder):
    return sorted((p for p in run_root(folder).glob('run*')
                   if p.is_dir() and re.fullmatch(r'run[1-9][0-9]*', p.name)
                   and (p/'run.json').is_file()), key=lambda p: int(p.name[3:]))


def training_seed_for_run(config, number, base):
    dataset = config.get('p_base')
    if dataset:
        for archive in reversed(completed_runs(dataset)):
            previous = int(archive.name[3:])
            if previous < number:
                seed = int(OmegaConf.load(archive/'config.yaml').SEED)
                return seed + 10 * (number - previous)
    return base + 10 * (number - 1)


def archived_training_outputs(run, pattern):
    """Find training files while ignoring nested aggregation snapshots."""
    generated = Path(run)/'generated'
    return [path for path in generated.rglob(pattern)
            if not {'aggregation_snapshots', 'reviewer_aggregations'}.intersection(
                path.relative_to(generated).parts)]


def training_outputs(folder, config, models=None):
    """Fingerprint output files without reading large checkpoints or tuning studies."""
    from train_gnn.model_settings import apply_model_settings

    root = (Path(folder)/'generated').resolve()
    roots = [(root, Path())]
    for model in models or config.model_type:
        source = Path(apply_model_settings(config, model).p_generated_files).resolve()
        if not source.is_relative_to(root):
            roots.append((source, Path('custom')/model))

    files = {}
    for source, prefix in roots:
        for directory, dirs, names in os.walk(source):
            excluded = {'.accumulate_cache', 'all_runs', 'aggregation_snapshots', 'reviewer_aggregations', 'logs', 'runs', 'optuna', 'umap', 'xai', 'evaluation', 'evaluation_summary', 'post_evaluation', 'retired_classifier_comparisons', 'niapu_comparison',
                        'aml_genomic_context', 'consensus_delta_beta', 'ewas_vs_niapu_vs_pna', 'external_classification', 'external_delta_beta',
                        'external_gene_expression_comparision', 'independent_classification_gse63409',
                        'models_vs_metrics_mean_std', 'pna_cpg_overlap', 'probe_degree_by_soft_label', 'training_validation_accuracy', 'accumulate_result', 'accumulate_results', 'accumulated_results'}
            dirs[:] = [name for name in dirs if name.lower() not in excluded]
            for name in names:
                path = Path(directory)/name
                if path.is_symlink() or not path.is_file():
                    continue
                stat = path.stat()
                key = prefix/path.relative_to(source)
                files[key] = (path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return files


def archive_training_run(folder, config, log, models=None, *, before, records=None):
    dataset = Path(folder)
    prepare_run_layout(dataset)
    folder = run_root(dataset)
    selected = list(models or config.model_type)
    # A lock keeps simultaneous archive publication from claiming the same number.
    import fcntl
    with (folder/'.training_runs.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = folder/f'run{next_run_number(dataset)}'
        temporary = Path(tempfile.mkdtemp(prefix='.training-run-', dir=folder))
        try:
            output = temporary/'generated'
            output.mkdir()
            for relative, fingerprint in training_outputs(dataset, config, selected).items():
                if before.get(relative) == fingerprint:
                    continue
                destination = output/relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(fingerprint[0], destination)
            (temporary/'logs').mkdir()
            shutil.copy2(log, temporary/'logs/train.log')
            shutil.copy2(Path(log).with_suffix('.utc.log'), temporary/'logs/train.utc.log')
            OmegaConf.save(config, temporary/'config.yaml')
            (temporary/'run.json').write_text(json.dumps({'models': selected}, indent=2)+'\n')
            if records is not None:
                from experiment_records import seal_run
                shutil.copytree(records, temporary/'logs', dirs_exist_ok=True)
                seal_run(temporary, selected)
            temporary.rename(target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    return target


def run_name(value):
    """Accept a positive run number or run<number>, never a filesystem path."""
    text = str(value)
    if text.isdigit():
        text = 'run'+text
    if not re.fullmatch(r'run[1-9][0-9]*', text):
        raise ValueError('Run must be a positive number or run<number>, e.g. 2 or run2')
    return text


def comparison_run(folder, value):
    """Load archived settings, relocating checkout paths in memory if needed."""
    folder = Path(folder).resolve()
    run = run_root(folder)/run_name(value)
    if not (run/'run.json').is_file() or not (run/'config.yaml').is_file():
        raise FileNotFoundError(f'Completed training run not found: {run}')
    config = OmegaConf.load(run/'config.yaml')
    previous = Path(config.get('p_base', str(folder)))
    if previous.is_absolute() and previous != folder:
        repo = Path(__file__).resolve().parents[2]
        previous_repo = previous.parents[1]
        # The archive configuration and its checksums remain immutable on disk.
        text = OmegaConf.to_yaml(config)
        for disease in ('breast_cancer_analysis', 'aml_analysis'):
            text = text.replace(str(previous_repo/disease) + '/', str(repo/disease) + '/')
        relocated = repo/previous.parent.name/previous.name
        text = text.replace(str(relocated) + '/', str(folder) + '/')
        config = OmegaConf.create(text)
    config.p_base = str(folder)+'/'
    manifest = json.loads((run/'run.json').read_text())
    return run, config, manifest['models']


def archived_generated_root(folder, run, current, model):
    """Mirror archive_training_run's standard and custom-root storage rules."""
    original = Path(current.p_generated_files).resolve()
    generated = Path(folder).resolve()/'generated'
    if original.is_relative_to(generated):
        return run/'generated'/original.relative_to(generated)
    return run/'generated'/'custom'/model
