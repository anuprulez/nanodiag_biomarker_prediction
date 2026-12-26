# DNA methylation biomarker analysis

This repository trains models to prioritise CpG sites for breast cancer and acute
myeloid leukaemia (AML), and provides the publication figures and their source tables.

The analyses cover [breast cancer](breast_cancer_analysis/README.md) and [AML](aml_analysis/README.md).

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

## 2. Choose the analysis

From the repository root, set `analysis` to the disease directory you want.
Keep the same Bash session for the remaining steps.

```bash
analysis=breast_cancer_analysis  # or aml_analysis
if [ "$analysis" = aml_analysis ]; then
  dataset=data_corr_0.2_knn_n_3000_n_neg_10000
else
  dataset=data_corr_0.33_knn_n_3000_n_neg_10000
fi
```

For archived predictions, restore the dataset configuration, preprocessed
data, model outputs and reference files at the paths in the
[Zenodo checklist](Zenodo_reproducibility.md). Then skip to
[Generate figures](#5-generate-figures). If the external reference is missing,
complete step 4 first.

### Reproduce the analysis from archived runs

After verification, preview the workflow for your disease with the external
inputs, independent cohort data, expression results and model caches restored.

```bash
python reproduction/reproduce.py aml --offline --dry-run
python reproduction/reproduce.py bc --offline --dry-run
```

Remove `--dry-run` to execute the selected workflow. With all five runs in
place, the script skips training, compares predictions, accumulates results
for all eight models and selects the published PNA runs and nodes for UMAP
and XAI. With fewer than five runs, it trains the missing runs. Use
`--models PNA` for a smaller analysis that omits the full model comparison.
Outputs go to `$analysis/$dataset/generated/`.

## 3. Preprocess, tune and train

Start in a fresh checkout with the prepared inputs listed in the
[breast cancer](breast_cancer_analysis/README.md) or [AML](aml_analysis/README.md)
guide. Preprocessing builds the graph and data splits. Tuning selects model
settings, and training saves predictions and checkpoints.

```bash
models=(PNA GCN GraphSAGE GATv2 GraphTransformer TabPFN TabICL XGBoost)
python "$analysis/run_pipeline.py" --stage preprocess --folder "$dataset"
python "$analysis/run_pipeline.py" --stage tune --folder "$dataset" --models "${models[@]}" --trials 25
python "$analysis/run_pipeline.py" --stage train --folder "$dataset"
```

Fresh training can produce different CpG selections. For the exact values
shown in the paper, see [Publication figures and source data](#publication-figures-and-source-data).

## 4. Build the external methylation reference

Skip this step if you restored the reference tables. The commands below
prepare TCGA-BRCA for breast cancer or GSE124413 for AML.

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

## 5. Generate figures

`accumulate` combines predictions and produces external evaluation reports.
`umap` plots the embeddings, and `xai` generates node explanations.
These commands use the pipeline defaults for prediction selection.

```bash
python "$analysis/run_pipeline.py" --stage accumulate --folder "$dataset"
python "$analysis/run_pipeline.py" --stage umap --folder "$dataset" --model PNA
python "$analysis/run_pipeline.py" --stage xai --folder "$dataset"
```

Find results under `$analysis/$dataset/generated/`. Append `--dry-run` to
preview a pipeline command. For offline accumulation, restore the external
inputs, expression results and model caches, then add `--offline`.

## Publication figures and source data

The [publication folder](publicaton_figures/) contains the final PDFs and
[Publication_Figure_Data.xlsx](publicaton_figures/Publication_Figure_Data.xlsx).
The workbook follows Figures 2–9 and S1–S27 in order. Each worksheet includes
source tables, plotting notes and a preview. Figure 1 is excluded.

- **S25** shows external support for AML at |Δβ| ≥ 0.30.
- **S26** shows external support for breast cancer at |Δβ| ≥ 0.30.
- **S27** shows the full methylation distributions for all 143 prioritised breast cancer CpGs across five pages.

## Preprocessing benchmark

Figures 2 and S1 compare ten preprocessing configurations. The workbook
records the selected validation and test scores and their source files.
