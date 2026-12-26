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


def settings(disease, kind):
    template = ROOT/'reproduction'/f'{disease}_{kind}.yaml'
    config = OmegaConf.create(template.read_text().replace('${repo_root}', ROOT.as_posix()))
    if kind == 'tuned':
        defaults = OmegaConf.load(template.with_name('training_defaults.yaml'))
        return OmegaConf.merge({}, defaults.shared, defaults[disease], config)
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


def install_settings(dataset, config, preprocessing):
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


def archived_runs(dataset, models, disease):
    generated = dataset/'generated/runs'
    legacy = dataset/'runs'
    directory = generated if generated.is_dir() else legacy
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
    return len(archives)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('disease', choices=DISEASES)
    parser.add_argument('--stage', choices=('all', 'prepare', 'tune', *STAGES), default='all')
    parser.add_argument('--models', nargs='+', default=['PNA'], help='Models used for training and accumulation')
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
        needed = 1 if args.stage in ('xai', 'umap') else 5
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
        elif stage == 'compare-predictions':
            for index in range(1, 6):
                pipeline(stage, '--run', str(index), *models)
        elif stage in ('xai', 'umap'):
            pipeline(stage)
        elif stage == 'accumulate':
            pipeline(stage, *models, *offline)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
