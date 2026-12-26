# Optuna hyperparameter optimization

## Published results for GSE58477 (Figure S2)

The primary analysis used `data_corr_0.2_knn_n_3000_n_neg_10000`
with a correlation threshold of 0.20, 3,000 nearest neighbours and 10,000 negative
examples. Optuna ran 25 trials per model with seed 32. The trial column
gives the zero-based trial ID selected by validation macro-F1. The last
three columns summarize five subsequent training runs on the same split
using seeds 82, 92, 102, 112 and 122. Values are means ± sample SD
across runs, rounded to three decimal places.

| Model | Trial | Trial validation macro-F1 | Five-run validation macro-F1 | Five-run test accuracy | Five-run test macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PNA | 5 | 0.8653 | 0.854 ± 0.007 | 0.842 ± 0.022 | 0.872 ± 0.018 |
| GCN | 4 | 0.8606 | 0.848 ± 0.002 | 0.838 ± 0.004 | 0.867 ± 0.004 |
| GraphSAGE | 23 | 0.8508 | 0.846 ± 0.011 | 0.831 ± 0.017 | 0.857 ± 0.019 |
| GATv2 | 15 | 0.8573 | 0.848 ± 0.006 | 0.847 ± 0.012 | 0.871 ± 0.014 |
| GraphTransformer | 18 | 0.8673 | 0.849 ± 0.017 | 0.831 ± 0.030 | 0.863 ± 0.025 |
| TabPFN | 20 | 0.7515 | 0.735 ± 0.022 | 0.748 ± 0.021 | 0.794 ± 0.017 |
| XGBoost | 0 | 0.7920 | 0.788 ± 0.003 | 0.761 ± 0.004 | 0.801 ± 0.003 |
| TabICL | 22 | 0.5868 | 0.575 ± 0.009 | 0.629 ± 0.009 | 0.697 ± 0.007 |

All five GNNs used a maximum of 200 epochs. Validation macro-F1 determined
both checkpoint selection and early stopping. Patience counts consecutive
epochs without improvement.

Only PNA varied early stopping patience during tuning. Trial 5 selected
**15 epochs** from 15, 20 and 25. GCN, GraphSAGE, GATv2 and GraphTransformer
used a fixed **7 epochs**. PNA therefore had a longer minimum patience than
the other GNNs. All five used a learning rate scheduler patience of 2 epochs.

The [published source workbook](../publicaton_figures/Publication_Figure_Data.xlsx)
contains the individual scores on the **Figure S2** sheet. The
[selected configuration](../reproduction/aml_tuned.yaml) records trial IDs
under `tuning_results` and settings under `model_overrides`. Model-specific
values take precedence over shared defaults.

### Selected GNN settings

These settings were shared across the five runs of each model. Learning
rate, weight decay and dropout are rounded to four significant figures.
The final column gives early stopping patience in epochs.

| Model | Layers | Hidden units | Batch size | Neighbours per hop | Learning rate | Weight decay | Dropout | Patience |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| PNA | 2 | 256 | 64 | [10, 5] | 0.001116 | 0.005222 | 0.1183 | 15 |
| GCN | 2 | 128 | 64 | [10, 5] | 0.002134 | 2.749e-05 | 0.1893 | 7 |
| GraphSAGE | 2 | 64 | 128 | [10, 5] | 0.004104 | 0.01429 | 0.3376 | 7 |
| GATv2 | 2 | 256 | 256 | [10, 10] | 0.002442 | 0.06061 | 0.303 | 7 |
| GraphTransformer | 2 | 256 | 256 | [10, 5] | 0.00687 | 0.06964 | 0.8483 | 7 |

## Running a new search

Use a separate working copy for new studies. Tuning can update the dataset
configuration and append trials to an existing study. The commands below
illustrate new searches with different budgets.

Run these commands from `aml_analysis` in the existing project environment:

```bash
python -m pip install -r train_gnn/requirements-optuna.txt
python run_pipeline.py --stage tune --trials 50
```

The published comparison includes PNA, GCN, GraphSAGE, GATv2, GraphTransformer, TabPFN,
TabICL and XGBoost. Each selected preprocessing combination in `config/config.yaml`
gets a separate study for each model. Preprocessing must already have completed.
Tuning does not change the shared config or recompute negative selection/splits.
`--stage all` runs preprocessing, tuning, training, XAI and prediction comparisons.
Every stage accepts `--folder <dataset-folder>`; without it the pipeline selects
all dataset folders. `config/config.yaml` is preprocessing-only; model/XAI defaults
are under `runtime_defaults` in `config/optuna.yaml`.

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
  --corr-threshold 0.2 --knn-neighbours 3000 --size-negative 10000 \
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

The shared ranges above apply to GCN, GraphSAGE, GATv2 and GraphTransformer.
For PNA, `spaces.PNA` overrides or extends these ranges.

| AML PNA parameter | Search range | Selected in trial 5 |
| --- | --- | --- |
| `batch_size` | 64, 128 | 64 |
| `hidden_dim` | 64, 128, 256 | 256 |
| `dropout` | 0.1–0.5 | 0.1183 |
| `embedding_dropout` | 0–0.2 | 0.0844 |
| `early_stopping_patience` | 15, 20, 25 | 15 |
| `neighbors_spread` | [10,5,5], [25,10,5], [50,25,10], [100,50,10] | [10,5] for two layers |
| `class_weight_power` | 0.5, 0.75, 1.0 | 0.75 |
| `pna_aggregation` | `full`, `mean_std` | `full` |
| `pna_scaling` | `full`, `sampled`, `identity` | `full` |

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

After each model completes, tuning creates or updates `<dataset>/config.yaml`
with its validation winner. Other model winners in that folder are preserved;
shared preprocessing settings are never overwritten. The config freezes AML
input paths, dimensions, seed provenance and per-model settings. Only successfully
tuned models enter its `model_type` list.

Training, XAI and comparisons use that dataset config. Normal artifacts are
organized in `generated/data`, `generated/plots` and `generated/models`;
comparisons export to `<dataset>/evaluation`. Optuna study exports remain in
`generated/optuna/<model>/` for reproducibility and optional standalone training.

```bash
python run_pipeline.py --stage tune --folder data_corr_0.2_knn_n_3000_n_neg_10000 --trials 50
python run_pipeline.py --stage train --folder data_corr_0.2_knn_n_3000_n_neg_10000
python run_pipeline.py --stage xai --folder data_corr_0.2_knn_n_3000_n_neg_10000
python run_pipeline.py --stage compare-predictions --folder data_corr_0.2_knn_n_3000_n_neg_10000
```

To export existing matching studies without running trials:

```bash
python train_gnn/tune_models.py --export-existing --corr-threshold 0.2 --knn-neighbours 3000 --size-negative 10000
```

Studies fingerprint preprocessing files, training settings, search settings, and
library versions. A changed objective cannot silently resume the same study.
To start again after changing inputs or search settings, move the existing model
study directory out of the way. Failed or interrupted preprocessing folders are
still subject to the preprocessing skip behavior described in README.md.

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

## Tune all eight models on GSE58477

Run from `aml_analysis` for the existing 72-sample graph.

```bash
python run_pipeline.py --stage tune --folder data_corr_0.2_knn_n_3000_n_neg_10000 --study-tag all_seed32 --trials 25
```

All models use the same trial budget and seed 32. Each study selects the highest
validation macro-F1 and evaluates that checkpoint once on the test partition.
Repeated invocations add trials. The selected settings update the dataset config.

The sampled scaling option caps training degrees at first-hop fanout when
computing the normalization histogram. This approximates target degrees because
bidirectional sampling can add reverse edges. Full scaling retains the original
histogram. Identity scaling disables degree-dependent scaling.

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
