# DNA methylation biomarker analysis

This repository trains models to prioritise CpG sites for breast cancer and acute
myeloid leukaemia (AML), and provides the publication figures and their source tables.

## 1. Set up the environment

Run from the repository root in Bash. The supplied environment targets Linux
with an NVIDIA GPU and CUDA 12.1. Breast cancer preprocessing also requires
`cc` or `gcc`.

```bash
conda env create -f env.yml
conda activate nanodiag_biomarker_gnn
python -m pip install "omegaconf>=2.3,<3" \
  -r breast_cancer_analysis/train_gnn/requirements-benchmark.txt \
  -r breast_cancer_analysis/train_gnn/requirements-sampling.txt
```

The expression figures need R with `limma` and `statmod`. If you don't already
have those packages, create the R environment and point the active Python
session to its R executable.

```bash
conda env create -f post_evaluation_support/environment-cross-cohort.yml
export RSCRIPT="$(conda run -n nanodiag-cross-cohort which Rscript)"
```

## 2. Choose your starting point

Run the following commands from the repository root. Choose one configuration
for the shell session. These are the main settings for the current figures.

| Analysis | `analysis` | `dataset` | `umap_run` |
| --- | --- | --- | --- |
| Breast cancer | `breast_cancer_analysis` | `data_corr_0.33_knn_n_3000_n_neg_10000` | `run1` |
| AML | `aml_analysis` | `data_corr_0.2_knn_n_3000_n_neg_10000` | `run4` |

```bash
analysis=breast_cancer_analysis  # or aml_analysis
if [ "$analysis" = aml_analysis ]; then
  dataset=data_corr_0.2_knn_n_3000_n_neg_10000
  umap_run=run4
else
  dataset=data_corr_0.33_knn_n_3000_n_neg_10000
  umap_run=run1
fi
```

### Reproducibility

To regenerate plots from archived predictions, restore the dataset's
`config.yaml`, `preprocessed/` and `generated/runs/run1/` through `run5/`,
plus the inputs and caches in the [breast cancer](breast_cancer_analysis/README.md)
or [AML](aml_analysis/README.md) guide. Then skip to
[Generate figures](#3-generate-figures). For the exact plotted values, use
the [publication workbook](#4-publication-figures-and-source-data).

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
produce different candidates from the archived paper runs. The [preprocessing benchmark](#preprocessing-benchmark) covers ten configurations.

If you haven't restored the external methylation reference, build it once
before generating figures.

```bash
(
  cd "$analysis"
  python external_evaluation/download_datasets.py
  if [ "$analysis" = breast_cancer_analysis ]; then
    python external_evaluation/build_tcga_reference.py
  else
    python external_evaluation/evaluate_datasets.py
    python external_evaluation/validate_results.py
  fi
)
```

## 3. Generate figures

```bash
python "$analysis/run_pipeline.py" --stage accumulate --folder "$dataset"
python "$analysis/run_pipeline.py" --stage umap --folder "$dataset" --run "$umap_run" --model PNA
```

Results are under `$analysis/$dataset/generated/`. Use `--dry-run` to preview
commands. Use `--offline` for accumulation with restored external inputs,
expression results and model caches.

For XAI, select the archived run, prediction group and node explicitly.
For example, to generate the breast cancer explanation in Figure 7, run

```bash
python breast_cancer_analysis/run_pipeline.py --stage xai \
  --folder data_corr_0.33_knn_n_3000_n_neg_10000 \
  --run run4 --model PNA --xai-group LP --node-id 8771
```

| Figure | Analysis | Run | Group | Node |
| --- | --- | --- | --- | --- |
| 7 and S18 | Breast cancer | run4 | LP | 8771 |
| S15 | Breast cancer | run4 | RN | 10208 |
| S6 | AML | run3 | LP | 8693 |
| S7 | AML | run1 | LP | 8693 |
| S8 | AML | run1 | RN | 10147 |

## 4. Publication figures and source data

The [publication folder](publicaton_figures/) contains the final PDFs and
[Publication_Figure_Data.xlsx](publicaton_figures/Publication_Figure_Data.xlsx).
The workbook follows Figures 2–9 and S1–S28 in order. Each worksheet includes
source tables, plotting notes and a preview. Figure 1 is excluded.

S23 uses archived AML cohorts. S26 and S27 show external support at
|Δβ| ≥ 0.30 for AML and breast cancer, respectively. S28 contains all five
pages of the ranked breast cancer methylation distributions.

## Preprocessing benchmark

Figures 2 and S1 compare ten preprocessing configurations. The workbook
records the selected validation and test scores and their source files.
For a fresh benchmark, preprocess and tune each configuration in
[`CONFIGURATIONS`](post_evaluation_support/publish_figures.py).
