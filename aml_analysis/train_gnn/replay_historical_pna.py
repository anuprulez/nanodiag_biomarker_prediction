"""Replay the logged AML PNA configuration without replacing the multi-seed archives."""
from pathlib import Path
import argparse
import ast
import csv
from datetime import datetime, timezone
import json
import statistics
import subprocess
import sys
import zipfile
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'data_corr_0.33_knn_n_3000_n_neg_10000'
HISTORY = BASE/'generated/reviewer_aggregations'


def prepare(folder, seed):
    from main import MODEL_OUTPUTS, model_configs
    conf = OmegaConf.load(BASE/'config.yaml')
    old = OmegaConf.load(BASE/'config.before_artifact_layout.yaml').model_overrides.PNA
    log = (HISTORY/'preexisting_log/train.log').read_text()
    settings = ast.literal_eval(log.split('Effective training settings: ',1)[1].splitlines()[0])
    # The actual training log records a 200-epoch ceiling, unlike the earlier template.
    old.n_epo = int(log.split('[Epoch 001 / ',1)[1].split(']')[0])
    settings['SEED'] = seed
    conf.model_type = 'PNA'
    conf.model_overrides = {'PNA': OmegaConf.merge(old, settings)}
    conf.SEED = seed
    conf.graph_sampling_seed = 32
    generated = folder/'generated'
    for key, path in [('p_generated_files',generated),('p_model',generated/'models'),
                      ('p_data',generated/'data'),('p_plot',generated/'plots')]:
        conf[key] = str(path)+'/'
    effective = model_configs(conf)[0][0]
    for key in MODEL_OUTPUTS:
        if key in effective and not Path(effective[key]).resolve().is_relative_to(generated):
            raise ValueError(f'Unsafe output path for {key}')
    for key,value in settings.items():
        assert effective[key] == value, key
    folder.mkdir()
    OmegaConf.save(conf,folder/'config.yaml')
    OmegaConf.save(effective,folder/'effective.yaml',resolve=True)


def replay(multi_seed=False):
    out = BASE/'generated'/('pna_multiseed_replay' if multi_seed else 'pna_historical_replay')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out.mkdir(parents=True)
    print(out,flush=True)
    with zipfile.ZipFile(HISTORY/'historical_before_retraining.zip') as archive:
        rows = csv.DictReader(archive.read('models_vs_metrics_mean_std/data/metrics_by_run.tsv').decode().splitlines(),delimiter='\t')
        old = [float(r['value']) for r in rows if r['model']=='PNA' and r['metric']=='te_acc']
    assert len(old)==5
    results = []
    for i in range(1,6):
        seed = 32 + 10*(i-1) if multi_seed else 32
        folder = out/(f'run{i}' if multi_seed else f'repeat{i}')
        prepare(folder, seed)
        with (folder/'train.log').open('w') as stream:
            subprocess.run([sys.executable,'-u',__file__,'--fit',str(folder)],cwd=HERE,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        metrics = json.loads((folder/'generated/data/all_metrics_PNA.json').read_text())
        acc = metrics['te_acc']
        with (folder/'generated/data/all_test_predictions_PNA.tsv').open() as stream:
            nodes = list(csv.DictReader(stream,delimiter='\t'))
        correct = sum(row['labels']==row['pred_labels'] for row in nodes)
        if abs(correct/len(nodes) - (acc[-1] if isinstance(acc,list) else acc)) > 1e-12:
            raise ValueError(f'Prediction accuracy mismatch in {folder}')
        results.append(dict(repeat=i,seed=seed,correct=correct,n_test=len(nodes),best_epoch=metrics['best_epoch'],
                            validation_macro_f1=metrics['best_val_macro_f1'],
                            test_accuracy=acc[-1] if isinstance(acc,list) else acc))
        print(results[-1],flush=True)
    scores = [r['test_accuracy'] for r in results]
    summary = dict(repeats=results,historical_mean=statistics.mean(old),
                   mean=statistics.mean(scores),sample_sd=statistics.stdev(scores),
                   note='Five distinct training seeds with graph sampling fixed at 32.' if multi_seed else 'Five fixed-seed repeats, not independent seeds. All repeats retained.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--fit':
        from main import run_training_config
        run_training_config(OmegaConf.load(Path(sys.argv[2])/'config.yaml'))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--multi-seed',action='store_true',help='Use training seeds 32, 42, 52, 62 and 72.')
        replay(parser.parse_args().multi_seed)
