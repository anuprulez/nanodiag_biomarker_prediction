# DNA methylation biomarker analysis

This repository trains models to prioritise CpG sites for breast cancer and acute
myeloid leukaemia (AML), then generates the figures and source tables for the paper.

## 1. Set up the environment

Run from the repository root in Bash. The supplied environment targets Linux
with an NVIDIA GPU and CUDA 12.1. Breast cancer preprocessing also requires
`cc` or `gcc`.

```bash
conda env create -f env.yml
conda activate nanodiag_biomarker_gnn
python -m pip install "omegaconf>=2.3,<3" "scanpy==1.11.5" \
  -r breast_cancer_analysis/train_gnn/requirements-benchmark.txt \
  -r breast_cancer_analysis/train_gnn/requirements-sampling.txt \
  -r breast_cancer_analysis/train_gnn/requirements-optuna.txt \
  -r breast_cancer_analysis/train_gnn/requirements-plotting.txt
```

The expression figures need R with `limma` and `statmod`. If you don't already
have those packages, create the R environment and point the active Python
session to its R executable.

```bash
conda env create -f post_evaluation_support/environment-cross-cohort.yml
export RSCRIPT="$(conda run -n nanodiag-cross-cohort which Rscript)"
```

## 2. Choose your starting point

Set these variables from the repository root. Change `analysis` to
`aml_analysis` to run AML.

```bash
analysis=breast_cancer_analysis
dataset=data_corr_0.33_knn_n_3000_n_neg_10000
```

### Reproducibility

To reproduce the paper, restore the released files in their original directory
layout. You need the prepared inputs, the external reference files, and
`generated/runs/run1` through `run5` for the selected dataset. The
[Zenodo file checklist](Zenodo_reproducibility.md) shows where each file goes.

If you restored the preprocessed files but need the released configs, run
`python reproduction/reproduce.py bc --stage prepare` from the repository root.
Use `aml` for AML. With the archived runs and references in place, go straight
to [Generate figures](#3-generate-figures).

### Train from scratch

Use a fresh checkout with the prepared inputs in the disease's `raw/` folder.
See the [BC data guide](breast_cancer_analysis/README.md) or
[AML data guide](aml_analysis/README.md) to prepare those files from GEO.

```bash
models=(PNA GCN GraphSAGE GATv2 GraphTransformer TabPFN TabICL XGBoost)
python "$analysis/run_pipeline.py" --stage preprocess --folder "$dataset"
python "$analysis/run_pipeline.py" --stage tune --folder "$dataset" --models "${models[@]}" --trials 25
python "$analysis/run_pipeline.py" --stage train --folder "$dataset"
```

The unfiltered training command appends five runs. To train one run for a
specific model, add `--models PNA` to the training command. Fresh training can
produce different candidates from the archived paper runs. The paper's
preprocessing heatmap also needs the first run from each of the
[ten configurations](#preprocessing-benchmark).

If you haven't restored the external methylation reference, build it once
before generating figures.

```bash
(
  cd "$analysis"
  python external_evaluation/download_datasets.py
  if [ "$analysis" = breast_cancer_analysis ]; then
    python external_evaluation/build_gse69914_reference.py
  else
    python external_evaluation/evaluate_datasets.py
    python external_evaluation/validate_results.py
  fi
)
```

## 3. Generate figures

```bash
python "$analysis/run_pipeline.py" --stage accumulate --folder "$dataset"
python "$analysis/run_pipeline.py" --stage xai --folder "$dataset"
python "$analysis/run_pipeline.py" --stage umap --folder "$dataset"
```

Look in `$analysis/$dataset/generated/`. The manuscript plots use runs 1–5;
when more runs are available, cumulative results also go to `all_runs/`.
Independent-cohort cross-validation figures are in
`independent_external_cohort/plots/`. Check `logs/<stage>.log` for details.
Add `--dry-run` to preview a command, or `--offline` to accumulation if all
external inputs and model caches are already available.

## 4. Export manuscript figure datasets

After generating figures for both diseases, run this from the repository root.

```bash
python run_pipeline.py --stage publish
```

The [Excel workbook](generated/all_figures_datasets/all_figures_datasets.xlsx)
contains a linked index and one sheet for each PDF in
[`publicaton_figures/`](publicaton_figures/), excluding Figure 1.

## Preprocessing benchmark

For a fresh benchmark, preprocess and tune each configuration in the
[`CONFIGURATIONS` list](post_evaluation_support/publish_figures.py), then run
one training job with the explicit eight-model list above. The macro-F1 heatmap
reads `run1` from each configuration. It is generated during accumulation or
publication export.
