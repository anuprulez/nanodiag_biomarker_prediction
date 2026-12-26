#!/usr/bin/env python3
"""Run the BC or AML pipeline using the inputs restored from Zenodo."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
DISEASES = {'bc': 'breast_cancer_analysis', 'aml': 'aml_analysis'}
EXTERNAL_INPUTS = {
    'bc': ('TCGA-BRCA.450.gz', 'GPL13534_probe_annotation.tsv'),
    'aml': ('GSE124413_series_matrix.txt.gz', 'GSE124413_matrix_processed.csv.gz'),
}
STAGES = ('train', 'compare-predictions', 'accumulate', 'xai', 'umap')


# Global values retained for exact compatibility with archived configurations.
# The disease templates supply the selected per-model overrides.
TRAINING_DEFAULTS = {
    'batch_size': 64, 'grad_clip_norm': 0.9563551257532924, 'hidden_dim': 256,
    'learning_rate': 0.0016268882355913081, 'weight_decay': 0.0018757300558958096,
    'dropout': 0.2159414126692356, 'gnn_layers': 1, 'feature_dropout': 0.0,
    'embedding_dropout': 0.0, 'heads': 4, 'lr_patience': 2, 'early_stopping_patience': 7,
}
# Publication workbook entries (run, prediction group, node). AML S6 and S7
# intentionally use different runs for the same node.
XAI_TARGETS = {
    'aml': ((3, 'LP', 8693), (1, 'LP', 8693), (1, 'RN', 10147)),
    'bc': ((4, 'LP', 8771), (4, 'RN', 10208)),
}
UMAP_RUN = {'aml': 4, 'bc': 1}


def settings(disease, kind):
    template = ROOT/'reproduction'/f'{disease}_{kind}.yaml'
    config = OmegaConf.create(template.read_text().replace('${repo_root}', ROOT.as_posix()))
    if kind == 'tuned':
        defaults_path = template.with_name('training_defaults.yaml')
        if defaults_path.is_file():
            defaults = OmegaConf.load(defaults_path)
            return OmegaConf.merge({}, defaults.shared, defaults[disease], config)
        # Older releases omitted the defaults file.
        epochs = {'aml': 200, 'bc': 100}
        return OmegaConf.merge(TRAINING_DEFAULTS, {'n_epo': epochs[disease]}, config)
    return config


def validate_inputs(config, disease):
    raw = [Path(config[key]) for key in ('p_arrays', 'p_sample_metadata', 'p_seeds',
                                          'p_mapper', 'p_platform')]
    preprocessed = Path(config.p_base_files)
    graph_tables = ('combined_pos_neg_signals', 'nedbit_features', 'out_genes',
                    'out_links', 'out_gene_rankings')
    files = raw + [Path(config.p_preprocessing_manifest), Path(config.p_split_manifest)]
    files += [preprocessed/f'{stem}_{disease}{split}.csv' for stem in graph_tables
              for split in ('', '_train', '_val', '_test')]
    files += [preprocessed/f'seed_features_{split}.csv' for split in ('train', 'val', 'test')]
    missing = [path for path in files if not path.is_file() or not path.stat().st_size]
    if missing:
        raise ValueError('Missing Zenodo inputs:\n' + '\n'.join(str(path) for path in missing))
    seed_digest = hashlib.sha256(Path(config.p_seeds).read_bytes()).hexdigest()
    recorded = json.loads(Path(config.p_preprocessing_manifest).read_text())
    if seed_digest != config.seed_provenance.seed_sha256 or seed_digest != recorded['seed_sha256']:
        raise ValueError('The restored seed file, preprocessing manifest, and released configuration differ')


def relocated(path, directory):
    """Resolve historical checkout prefixes and train_gnn-relative paths."""
    text = path.read_text()
    for name in DISEASES.values():
        text = re.sub(r'(?<=: )/[^\s]+?/' + name + '/', str(ROOT/name) + '/', text)
    return OmegaConf.create(re.sub(r'(?<=: )\.\./', str(directory) + '/', text))


def install_settings(dataset, config, preprocessing, *, dry_run=False):
    pending = []
    for filename, values in [('config.yaml', config), ('preprocessing_config.yaml', preprocessing)]:
        path = dataset/filename
        if path.exists():
            saved = relocated(path, dataset.parent)
            if OmegaConf.to_container(saved, resolve=True) != OmegaConf.to_container(values, resolve=True):
                raise ValueError(f'{path} differs from the release. Use a separate checkout for reproduction.')
            if OmegaConf.load(path) == saved:
                continue
        pending.append((path, values))
    if dry_run:
        return
    for path, values in pending:
        temporary = path.with_suffix('.yaml.part')
        OmegaConf.save(values, temporary)
        temporary.replace(path)


def prepare_reference(root, disease, offline, execute):
    evaluation = root/'external_evaluation'
    sources = [evaluation/'raw'/file for file in EXTERNAL_INPUTS[disease]]
    missing = [path for path in sources if not path.is_file() or not path.stat().st_size]
    if missing:
        if offline:
            raise ValueError('Missing offline methylation sources:\n' + '\n'.join(str(path) for path in missing))
        execute('external_evaluation/download_datasets.py')
    results = evaluation/'results' / ('TCGA-BRCA' if disease == 'bc' else '.')
    tables = [results/file for file in
              ('shared_cpg_statistics.tsv', 'cpg_gene_beta_comparison.tsv')]
    if not all(path.is_file() and path.stat().st_size for path in tables):
        execute('external_evaluation/build_tcga_reference.py' if disease == 'bc'
                else 'external_evaluation/evaluate_datasets.py')


def verify_checksums(run, models):
    """Check the files sealed by experiment_records.seal_run, including checkpoints."""
    manifest = run/'SHA256SUMS'
    if not manifest.is_file():
        raise ValueError(f'Missing archive checksums: {manifest}')
    entries = {}
    for line in manifest.read_text().splitlines():
        digest, sep, name = line.partition('  ')
        path = run/name
        if (not sep or not re.fullmatch('[a-f0-9]{64}', digest) or name in entries
                or not path.resolve().is_relative_to(run.resolve()) or not path.is_file()):
            raise ValueError(f'Invalid checksum entry or missing artifact in {manifest}: {name}')
        actual = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                actual.update(block)
        if actual.hexdigest() != digest:
            raise ValueError(f'Checksum mismatch: {path}')
        entries[name] = digest
    required = {'config.yaml', 'run.json', 'logs/manifest.json'}
    required.update(f'logs/{model}/{file}' for model in models
                    for file in ('record.json', 'effective.yaml', 'metrics.json', 'test_nodes.tsv'))
    missing = required.difference(entries)
    if missing:
        raise ValueError(f'{manifest} lacks required entries: {sorted(missing)}')
    for model in models:
        record = json.loads((run/'logs'/model/'record.json').read_text())
        for checkpoint, expected in record['checkpoints'].items():
            if not any(Path(name).name == checkpoint and digest == expected
                       for name, digest in entries.items()):
                raise ValueError(f'{manifest} lacks checkpoint: {checkpoint}')


def run_directory(dataset):
    generated = dataset/'generated/runs'
    return generated if generated.is_dir() else dataset/'runs'


def archived_runs(dataset, models, disease):
    directory = run_directory(dataset)
    archives = sorted((path for path in directory.glob('run*') if path.name[3:].isdigit()),
                      key=lambda path: int(path.name[3:]))
    if [path.name for path in archives] != [f'run{i}' for i in range(1, len(archives) + 1)] or len(archives) > 5:
        raise ValueError('Expected a consecutive run1–run5 archive series. Use a clean checkout for retraining.')
    first_seed = {'bc': 32, 'aml': 82}[disease]
    for index, path in enumerate(archives):
        manifest = path/'run.json'
        if not manifest.is_file() or not (path/'config.yaml').is_file():
            raise ValueError(f'Incomplete training archive: {path}')
        available = json.loads(manifest.read_text())['models']
        if not set(models).issubset(available):
            raise ValueError(f'{path} does not contain all requested models: {", ".join(models)}')
        if OmegaConf.load(path/'config.yaml').SEED != first_seed + 10 * index:
            raise ValueError(f'{path}: archive seed differs from the release seed schedule')
        verify_checksums(path, available)
    if archives:
        print(f'{disease}: verified SHA256SUMS for {len(archives)} training archives', flush=True)
    return len(archives)


def check_curves(base, disease):
    import openpyxl
    from statistics import mean, pstdev

    # Recreate the published summaries, including zero population SD for one run.
    workbook = openpyxl.load_workbook(ROOT/'publicaton_figures/Publication_Figure_Data.xlsx',
                                      read_only=True, data_only=True)
    sheet = workbook['Figure S9' if disease == 'aml' else 'Figure S16']
    expected = {}
    for model in ('GCN', 'GATv2', 'GraphSAGE', 'GraphTransformer', 'PNA'):
        histories = [json.loads((run_directory(base)/f'run{i}'/'generated/data'/
                                 f'all_metrics_{model}.json').read_text()) for i in range(1, 6)]
        for split, key in [('training', 'tr_acc'), ('validation', 'val_acc')]:
            for epoch in range(max(len(h[key]) for h in histories)):
                values = [h[key][epoch] for h in histories if len(h[key]) > epoch]
                expected[model, split, epoch + 1] = mean(values), pstdev(values), len(values)
    count = len(expected)
    for row in sheet.iter_rows(min_row=9, max_row=8 + count, max_col=8, values_only=True):
        _, model, split, epoch, avg, sd, n, _ = row
        key = (model, split, epoch)
        if key not in expected or avg is None or sd is None:
            raise ValueError(f'{sheet.title}: unexpected or incomplete curve row {key}')
        a, b, runs = expected.pop(key)
        if not (abs(a - avg) <= 1e-12 and abs(b - sd) <= 1e-12 and n == runs):
            raise ValueError(f'{sheet.title}: {model} {split} epoch {epoch} differs')
    if expected:
        raise ValueError(f'Missing rows in {sheet.title}')
    print(f'{sheet.title}: {count} published means, SDs and run counts matched')
    workbook.close()


def verify(disease):
    directory = ROOT / DISEASES[disease]
    sys.path.insert(0, str(directory))
    from pipeline_support.training_runs import set_training_seeds
    from train_gnn.model_settings import apply_model_settings

    def compare(config, path):
        expected = OmegaConf.to_container(relocated(path, directory), resolve=True)
        actual = OmegaConf.to_container(config, resolve=True)
        if expected != actual:
            for k in sorted(expected.keys() | actual.keys()):
                if k not in actual or k not in expected or actual[k] != expected[k]:
                    print(path.name, k, str(actual.get(k))[:150], str(expected.get(k))[:150])
            raise ValueError(f'Configuration mismatch: {path}')

    frozen = settings(disease, 'tuned')
    base = Path(frozen.p_base)
    compare(settings(disease, 'preprocessing'), base/'preprocessing_config.yaml')
    compare(frozen, base/'config.yaml')
    if archived_runs(base, frozen.model_type, disease) != 5:
        raise ValueError('Restore all five runs')
    check_curves(base, disease)
    checked = 0
    for number in range(1, 6):
        run = run_directory(base)/f'run{number}'
        current = settings(disease, 'tuned')
        set_training_seeds(current, number)
        compare(current, run/'config.yaml')
        for model in json.loads((run/'run.json').read_text())['models']:
            effective = apply_model_settings(current, model)
            compare(effective, run/'logs'/model/'effective.yaml')
            checked += 1
        metrics = json.loads((run/'generated/data/all_metrics_PNA.json').read_text())
        scores = metrics['val_macro_f1']
        best = scores.index(max(scores)) + 1
        pna = apply_model_settings(current, 'PNA')
        if (pna.checkpoint_selection_metric != 'macro_f1' or metrics['best_epoch'] != best
                or metrics['completed_epochs'] - best != pna.early_stopping_patience):
            raise ValueError(f'Unexpected checkpoint or stopping epoch in {run}')
    print(f'{disease}: preprocessing, training, 5 runs, {checked} effective configurations and 5 PNA histories matched')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('disease', choices=DISEASES)
    parser.add_argument('--stage', choices=('all', 'prepare', 'tune', 'verify', *STAGES), default='all',
                        help='verify checks all five archives, model settings and publication curves read-only')
    parser.add_argument('--models', nargs='+', help='Default: all released models. Use --models PNA for a subset.')
    parser.add_argument('--trials', type=int, help='Additional Optuna trials for --stage tune')
    parser.add_argument('--offline', action='store_true', help='Use restored external cohort and expression caches')
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs and print commands without writing files')
    args = parser.parse_args()
    root = ROOT/DISEASES[args.disease]
    frozen = settings(args.disease, 'tuned')
    preprocessing = settings(args.disease, 'preprocessing')
    dataset = Path(frozen.p_base)
    if dataset.parent != root or dataset != Path(preprocessing.p_base) or frozen.corr_threshold != preprocessing.corr_threshold:
        raise ValueError('Training and preprocessing datasets must agree')
    if args.stage == 'verify' and args.models:
        parser.error('verify checks all released models; omit --models')
    if args.models is None:
        args.models = ['PNA'] if args.stage in ('xai', 'umap') else list(frozen.model_type)
    if not set(args.models).issubset(frozen.model_type):
        parser.error('Choose models from the released configuration')
    if args.stage not in ('prepare', 'tune') and 'PNA' not in args.models:
        parser.error('Choose PNA, optionally with other models from the released configuration')

    def execute(script, *arguments):
        command = [sys.executable, str(root/script), *arguments]
        print(' '.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=root, check=True)

    def pipeline(stage, *arguments):
        execute('run_pipeline.py', '--stage', stage, '--folder', dataset.name, *arguments)

    validate_inputs(frozen, args.disease)
    if args.stage == 'verify':
        verify(args.disease)
        return
    # Compare before launching any external commands, even on dry runs and early exits.
    install_settings(dataset, frozen, preprocessing, dry_run=True)
    print(f'{args.disease.upper()}: restored inputs verified in {dataset}', flush=True)
    if args.stage == 'prepare':
        if not args.dry_run:
            install_settings(dataset, frozen, preprocessing)
        return
    if args.stage == 'tune':
        if archived_runs(dataset, [], args.disease):
            raise ValueError('Run a new optimisation in a checkout without existing run archives')
        if not args.dry_run:
            install_settings(dataset, frozen, preprocessing)
        trials = ['--trials', str(args.trials)] if args.trials is not None else []
        pipeline('tune', '--models', *args.models, *trials)
        return

    requested = STAGES if args.stage == 'all' else (args.stage,)
    count = archived_runs(dataset, args.models, args.disease)
    if args.stage == 'train' and count == 5:
        print('All five training runs are already archived.')
        return
    if 'train' not in requested:
        needed = {'xai': max(run for run, _, _ in XAI_TARGETS[args.disease]),
                  'umap': UMAP_RUN[args.disease]}.get(args.stage, 5)
        if count < needed:
            raise ValueError(f'{args.stage} requires {needed} archived run(s); found {count}')
    if args.offline and 'accumulate' in requested:
        cache = (root/'external_evaluation/raw/GSE63409_series_matrix.txt.gz'
                 if args.disease == 'aml' else
                 dataset/'generated/.accumulate_cache/independent/source/GSE52865_series_matrix.txt.gz')
        if not cache.is_file() or not cache.stat().st_size:
            raise ValueError(f'Missing independent GEO cache: {cache}. Restore it or run online.')
    if set(requested) & {'compare-predictions', 'accumulate'}:
        prepare_reference(root, args.disease, args.offline, execute)
    if not args.dry_run:
        install_settings(dataset, frozen, preprocessing)
    offline = ['--offline'] if args.offline else []
    models = ['--models', *args.models]
    for stage in requested:
        if stage == 'train':
            for _ in range(count, 5):
                pipeline(stage, *models)
            if count < 5 and not args.dry_run:
                if archived_runs(dataset, args.models, args.disease) != 5:
                    raise ValueError('Training did not produce all five archives')
        elif stage == 'compare-predictions':
            for index in range(1, 6):
                pipeline(stage, '--run', str(index), *models, *offline)
        elif stage == 'xai':
            for run, group, node in XAI_TARGETS[args.disease]:
                pipeline(stage, '--run', f'run{run}', '--model', 'PNA',
                         '--xai-group', group, '--node-id', str(node))
        elif stage == 'umap':
            pipeline(stage, '--run', f'run{UMAP_RUN[args.disease]}', '--model', 'PNA')
        elif stage == 'accumulate':
            # Both pipelines enable the extra manuscript plots only without a filter.
            selection = [] if set(args.models) == set(frozen.model_type) else models
            pipeline(stage, *selection, *offline)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
