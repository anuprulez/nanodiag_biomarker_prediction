# Optuna hyperparameter optimization

## Published results for GSE66695 (Figure 4)

The primary analysis used `data_corr_0.33_knn_n_3000_n_neg_10000`
with a correlation threshold of 0.33, 3,000 nearest neighbours and 10,000 negative
examples. Optuna ran 25 trials per model with seed 32. The trial column
gives the zero-based trial ID selected by validation macro-F1. The last
three columns summarize five subsequent training runs on the same split
using seeds 32, 42, 52, 62 and 72. Values are means ± sample SD
across runs, rounded to three decimal places.

| Model | Trial | Trial validation macro-F1 | Five-run validation macro-F1 | Five-run test accuracy | Five-run test macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PNA | 8 | 0.8859 | 0.870 ± 0.009 | 0.730 ± 0.009 | 0.785 ± 0.006 |
| GCN | 12 | 0.8619 | 0.855 ± 0.005 | 0.725 ± 0.008 | 0.783 ± 0.007 |
| GraphSAGE | 22 | 0.8724 | 0.863 ± 0.006 | 0.728 ± 0.013 | 0.781 ± 0.011 |
| GATv2 | 23 | 0.8705 | 0.852 ± 0.008 | 0.722 ± 0.010 | 0.779 ± 0.008 |
| GraphTransformer | 23 | 0.8691 | 0.863 ± 0.006 | 0.729 ± 0.011 | 0.784 ± 0.009 |
| TabPFN | 8 | 0.5307 | 0.561 ± 0.040 | 0.529 ± 0.011 | 0.602 ± 0.011 |
| TabICL | 7 | 0.6197 | 0.606 ± 0.014 | 0.558 ± 0.008 | 0.622 ± 0.007 |
| XGBoost | 24 | 0.5791 | 0.565 ± 0.010 | 0.472 ± 0.007 | 0.548 ± 0.006 |

All five GNNs used a maximum of 200 epochs. Validation macro-F1 determined
both checkpoint selection and early stopping. Patience counts consecutive
epochs without improvement.

All five breast cancer GNNs, including PNA, used a fixed early stopping
patience of **30 epochs** and a learning rate scheduler patience of 7 epochs.
PNA trial 8 used the same stopping rule as the other GNNs.

The [published source workbook](../publicaton_figures/Publication_Figure_Data.xlsx)
contains the individual scores on the **Figure 4** sheet. The
[selected configuration](../reproduction/bc_tuned.yaml) records trial IDs
under `tuning_results` and settings under `model_overrides`. Model-specific
values take precedence over shared defaults.

### Selected GNN settings

These settings were shared across the five runs of each model. Learning
rate, weight decay and dropout are rounded to four significant figures.
The final column gives early stopping patience in epochs.

| Model | Layers | Hidden units | Batch size | Neighbours per hop | Learning rate | Weight decay | Dropout | Patience |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| PNA | 3 | 128 | 512 | [10, 5, 5] | 0.00275 | 0.06107 | 0.3472 | 30 |
| GCN | 1 | 128 | 64 | [10] | 0.002994 | 4.31e-05 | 0.1629 | 30 |
| GraphSAGE | 3 | 256 | 512 | [10, 5, 5] | 0.002742 | 0.006098 | 0.6172 | 30 |
| GATv2 | 1 | 128 | 512 | [10] | 0.003524 | 1.7e-05 | 0.04185 | 30 |
| GraphTransformer | 2 | 128 | 512 | [10, 5] | 0.00264 | 0.0001564 | 0.3032 | 30 |

## Running a new search

Use a separate working copy for new studies. Tuning can update the dataset
configuration and append trials to an existing study. The commands below
illustrate new searches with different budgets.

Run these commands from `breast_cancer_analysis` in the existing project environment:

```bash
python -m pip install -r train_gnn/requirements-optuna.txt
python run_pipeline.py --stage tune --trials 50
```

The published comparison includes PNA, GCN, GraphSAGE, GATv2, GraphTransformer, TabPFN,
TabICL and XGBoost. Each selected preprocessing combination in `config/config.yaml`
gets a separate study for each model. Preprocessing must already have completed.
Tuning does not change the shared config or recompute negative selection/splits.
`--stage all` performs preprocessing, validation, tuning, training, XAI and prediction comparison in order.
Model/XAI defaults and output templates are under `runtime_defaults` in
`config/optuna.yaml`; `config/config.yaml` is preprocessing-only.

Select a smaller set of models or apply a time limit:

```bash
python run_pipeline.py --stage tune --models PNA XGBoost --trials 30 --timeout 7200
```

`--trials` is the number of **additional** trials per model per dataset on each
invocation. `--timeout` is seconds per model per dataset, checked between trials.
The actual total budget multiplies by the number of dataset configurations and
models. Trials run sequentially. Repeating a command resumes its SQLite studies
and seeded sampler state. CPU and GPU numerical results can differ.

Use the tuner directly to select a single dataset or a custom search space:

```bash
python train_gnn/tune_models.py \
  --corr-threshold 0.33 --knn-neighbours 3000 --size-negative 10000 \
  --models PNA XGBoost --trials 30 \
  --search-space config/optuna.yaml
```

## Search spaces

Edit `config/optuna.yaml` to adjust these initial ranges. They are starting
search ranges, not claims that the optimal values lie inside them.

| GNN parameter | Search range |
| --- | --- |
| `batch_size` | 64, 128, 256, 512 |
| `grad_clip_norm` | 0.5–5, logarithmic |
| `hidden_dim` | 32, 64, 128, 256 |
| `learning_rate` | 0.00001–0.01, logarithmic |
| `weight_decay` | 0.000001–0.1, logarithmic |
| `dropout` | 0–0.9 |
| `gnn_layers` | 1–3 |
| `heads` (GATv2 / GraphTransformer) | 1, 2, 4, 8 |
| `neighbors_spread` | [10], [10,5], [10,5,5] |
| `embedding_dropout` | 0–0.3 |
| `feature_dropout` | 0–0.2 |

Attention heads must divide the hidden dimension. The tuner truncates the
neighbourhood template or repeats its last entry to match the layer count.
Set `hpo_device` to `cpu` or `cuda` to select the device explicitly.

| XGBoost parameter | Search range |
| --- | --- |
| `n_estimators` | 200–2000, step 100 |
| `max_depth` | 3–10 |
| `learning_rate` | 0.005–0.3, logarithmic |
| `min_child_weight` | 0.1–30, logarithmic |
| `subsample` | 0.5–1 |
| `colsample_bytree` | 0.5–1 |
| `gamma` | 0–5 |
| `reg_alpha` | 0.00000001–10, logarithmic |
| `reg_lambda` | 0.000001–100, logarithmic |
| `max_bin` | 128, 256, 512 |

XGBoost uses histogram trees. The dataset's `config.yaml` stores its selected
settings under `model_overrides.XGBoost.estimator_params`. The default
`tabular_patience` is 30. XGBoost runs on CPU by default. Use
`tabular_threads` to control CPU parallelism or `tabular_device: cuda` for GPU.

## TabPFN and TabICL

These pretrained models have optional **inference** searches, enabled explicitly:

```bash
python run_pipeline.py --stage tune --models TabPFN TabICL --trials 20
```

| Model | Tunable settings in this implementation |
| --- | --- |
| TabPFN | `n_estimators`: 4/8/16/32; `softmax_temperature`: 0.5–1.5; `balance_probabilities`: false/true; `average_before_softmax`: false/true |
| TabICL | `n_estimators`: 4/8/16/32; `softmax_temperature`: 0.5–1.5; `outlier_threshold`: 2–8; `feat_shuffle_method`: latin/random; `class_shuffle_method`: shift/none; `average_logits`: false/true |

The checkpoint weights are fixed; no neural weight fine-tuning is performed.
Checkpoint paths remain the explicit verified versions from the project config.
Temperature changes confidence; its effect on argmax classification can be
limited, so macro F1 may be insensitive to it. `tabular_preprocessing` is fixed
per study (`original` by default); it can be compared in separate studies.
Additional possible experiments include TabICL `norm_methods` and TabPFN
`inference_config` preprocessing choices, but these structured parameters are
not included in the supplied scalar search spaces. Device, caching, precision,
and inference batch sizes primarily control speed and memory, and are fixed.

## Validation and saved results

The objective maximizes **validation macro-F1**. Every trial uses the existing
CpG-level partitions.
Scalers are fitted on training nodes. Models fit training labels only; validation
controls selection and early stopping. Once Optuna selects a winner, tuning loads that checkpoint
and computes held-out test metrics without refitting. The validation macro-F1
in the log and output JSON files comes from the winning trial. GNNs use Optuna median pruning and early stopping;
XGBoost uses validation loss for early stopping. Its iteration counts
are upper budgets, and actual selected iterations are recorded in the study.

Results are stored under:

```text
data_corr_<corr>_knn_n_<knn>_n_neg_<negative>/generated/optuna/<model>/
  study.sqlite3
  sampler.joblib
  trials.csv
  best_params.json
  test_metrics.json         # held-out metrics from the winning checkpoint
  best_config.yaml
  best_model.pt              # GNN weights
  best_model.joblib          # tabular estimator plus scaler, instead of .pt
  prepared/                 # isolated feature/graph exports
  trial_00000/              # checkpoint, and GNN validation history
```

After each model finishes successfully, tuning writes its validation winner to
`<dataset-folder>/config.yaml`. The shared preprocessing config is not changed.
The dataset config contains the preprocessing snapshot with absolute root/input
paths, model-specific overrides, plotting/XAI settings and tuning provenance.
Only successfully tuned model names enter its `model_type` list. Models within
one dataset share `generated/data`, `generated/plots` and `generated/models`
with model-specific filenames;
Optuna `best_config.yaml` files remain standalone per-model trial exports.

Training, XAI and comparisons use the dataset config directly:

```bash
python train_gnn/main.py --config data_corr_0.33_knn_n_3000_n_neg_10000/config.yaml
python train_gnn/run_xai_explainer.py --config data_corr_0.33_knn_n_3000_n_neg_10000/config.yaml --node-name cg00000001_GENE
python external_evaluation/run_comparisons.py --config data_corr_0.33_knn_n_3000_n_neg_10000/config.yaml --models PNA
```

Or use `python run_pipeline.py --stage train` for all existing dataset folders,
or add `--folder <dataset-folder>` to select one. The same selection works with
`--stage preprocess`, `tune`, `xai` and `compare-predictions`. Missing dataset configs require tuning first.
To create configs from already completed matching Optuna studies without training:

```bash
python train_gnn/tune_models.py --export-existing
```

Per-model `generated/optuna/<model>/best_config.yaml` remains an optional export
for a separate fresh training run into that study's `final/` folder. The main
pipeline uses the dataset-root config and the split generated subfolders.
Each dataset also has `evaluation/` for comparison outputs and `logs/` for stage logs.

Studies fingerprint preprocessing files, training settings, search settings, and
library versions. A changed objective cannot silently resume the same study.
To start again after changing inputs or search settings, move the existing model
study directory out of the way. Completed preprocessing manifests are skipped; incomplete existing folders can be rebuilt.

## Verification

The integration tests run two-epoch synthetic GNN trials for all five families,
short real XGBoost trials, resume studies without restarting the
sampler, check the exported estimator parameters, and reject changed settings.
They also compare optional foundation search names against installed classifier
constructors; they do not download or run foundation checkpoints.

```bash
python -m unittest discover -s train_gnn -p 'test_optuna_tuning.py'
```

Parameter/API references:
[Optuna studies](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.create_study.html),
[Optuna trials and pruning](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.trial.Trial.html),
[XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html),
[TabPFN classifier](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/classifier.py),
[TabICL classifier](https://tabicl.readthedocs.io/en/latest/api.html).

## Additional tuning options

TabPFN and TabICL default to `tabular_device: auto` in tuning and ordinary
training, allowing their libraries to select the available GPU. XGBoost
defaults to CPU. An explicit `tabular_device: cpu` or `cuda` is respected.
TabPFN still requires an explicit opt-in for large CPU datasets: set
`TABPFN_ALLOW_CPU_LARGE_DATASET=1` before running if CPU execution is intended.
The GPU fix does not require editing existing configs or deleting studies.

The standard search now tunes neighborhood templates, embedding dropout and
feature dropout for every GNN. Attention heads are listed explicitly under
`spaces.GATv2` and `spaces.GraphTransformer`. Optuna stores neighborhood
choices as JSON strings internally; `best_config.yaml` and `best_params.json`
export the actual per-hop list applied to the selected layer count. Legacy
`spaces.Attention` and `neighbor_fanout` searches remain supported.
Because this changes the search objective/fingerprint, use a new study group
for the expanded search, preserving previous results:

```bash
python train_gnn/tune_models.py --models PNA GCN GraphSAGE GATv2 GraphTransformer   --study-tag expanded_gnn --trials 50
```

The `models` list in `config/optuna.yaml` is unchanged; `--models` overrides it
when running the GNN search above.
