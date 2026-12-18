# Methylation biomarker analysis: breast cancer and AML

This repository provides parallel workflows for breast cancer (BC) and acute
myeloid leukemia (AML): methylation preprocessing, CpG graph construction,
NIAPU label propagation, graph-model training, prediction explanation, external
methylation comparison, and cross-cohort expression follow-up.

This overview consolidates the [BC README](breast_cancer_analysis/README.md) and
[AML README](aml_analysis/README.md). Consult those documents for disease-specific
configuration, statistical models and detailed output descriptions.

## Project organization

| Directory | Purpose |
| --- | --- |
| [breast_cancer_analysis/](breast_cancer_analysis/README.md) | BC pipeline, configuration and evaluation. |
| [aml_analysis/](aml_analysis/README.md) | AML pipeline, configuration and evaluation. |
| [post_evaluation_support/](post_evaluation_support/README.md) | Shared patient-classifier, expression, publication-plot and validation code. |

Each disease has its own `run_pipeline.py`. Run its stage commands from the
chosen disease directory. Run `reproduction/reproduce.py` from the repository root.
Relative dataset paths resolve under the disease directory.

Both disease directories use the same structure for Python code.
`run_pipeline.py` is the command-line entry point. Pipeline configuration,
seed provenance, and artifact management live in `pipeline_support/`.
Stage implementations live in `preprocess_raw_data/`, `train_gnn/`, and
`external_evaluation/`. Pipeline-level tests live in `tests/`.

## Environment and inputs

Create the Python environment from the repository root. The sampling
requirements target PyTorch 2.5.1 with CUDA 12.1. Use matching PyG extensions
if your PyTorch or CUDA build differs.

```bash
conda env create -f env.yml
conda activate nanodiag_biomarker_gnn
python -m pip install "omegaconf>=2.3,<3" "scanpy==1.11.5" \
  -r breast_cancer_analysis/train_gnn/requirements-benchmark.txt \
  -r breast_cancer_analysis/train_gnn/requirements-sampling.txt \
  -r breast_cancer_analysis/train_gnn/requirements-optuna.txt \
  -r breast_cancer_analysis/train_gnn/requirements-plotting.txt
```

Graph preprocessing uses `nedbit-features-calculator`; AML also uses
`apu-label-propagation`. BC builds its bundled label-propagation source with
`cc` or `gcc`.

Cross-cohort expression analysis also uses R with `limma` and `statmod`. Keep
the Python environment active and point `RSCRIPT` to an R installation with
both packages. The [cross-cohort environment file](post_evaluation_support/environment-cross-cohort.yml)
can provide a separate R environment. Run `conda env create -f
post_evaluation_support/environment-cross-cohort.yml` to create it.

External GEO datasets, independent cohorts,
expression data and the exact TabPFN and TabICL checkpoints can be downloaded
during the workflows below or restored from their caches.

## Reproducibility

| Starting point | Workflow |
| --- | --- |
| Prepared original-cohort files in `raw/` | [Run the experiment from scratch](#run-the-experiment-from-scratch), including graph preprocessing, optimisation and training. |
| Zenodo `raw/` and complete `preprocessed/` | [Run from preprocessed datasets](#run-from-preprocessed-datasets), reusing the released splits and tuned settings. |
| Zenodo inputs and all five published run archives | [Reproduce the published results](#reproduce-the-published-results) from the original predictions. |

### Run the experiment from scratch

Use a fresh checkout for a new experiment. For each disease, populate its
`raw/` directory before running graph preprocessing. Either restore the prepared
original-cohort files from Zenodo or rebuild them from GEO using the preparation
scripts below. The [Zenodo packaging guide](Zenodo_reproducibility.md) lists the
files to keep.

| Disease | Original inputs expected by `config/config.yaml` |
| --- | --- |
| BC | `raw/GSE66695_matrix_processed.txt.gz`, `raw/sample_metadata.tsv`, `raw/probe_genes.csv`, `raw/seed_probes.csv`, and `raw/GPL13534_platform.csv` |
| AML | `raw/harmonised/combined_beta_cpg_gene.tsv.gz`, `raw/harmonised/sample_metadata.tsv`, `raw/harmonised/cpg_gene_mapping.tsv`, `raw/aml_top200_cpg_gene_delta_beta.tsv`, and `raw/GPL13534_probe_annotation.tsv` |
| Both | `raw/snp_7998probes.vh20151030.txt` and `raw/cross_reactive_probes.csv` |

For AML, supply the GPL13534 platform snapshot or SOFT file and the two
probe exclusion lists. From `aml_analysis/`:

```bash
python preprocess_raw_data/download_geo_datasets.py
python preprocess_raw_data/harmonise_geo_datasets.py
python preprocess_raw_data/annotate_combined_beta.py --apply
python preprocess_raw_data/select_aml_differential_cpgs.py
```

For BC, supply the two exclusion lists and the original `raw/seed_probes.csv`
as a bootstrap input. The GSE66695 preparation script reads this seed file
before reconstructing the MeinteR seed list. From `breast_cancer_analysis/`:

```bash
python external_evaluation/download_datasets.py
python preprocess_raw_data/prepare_gse66695.py --output-dir raw
```

Repeat the following commands inside **each** disease directory. The model
list runs the eight-model benchmark. Use `models=(PNA)` for the PNA-only workflow.

```bash
dataset=data_corr_0.33_knn_n_3000_n_neg_10000
models=(PNA GCN GraphSAGE GATv2 GraphTransformer TabPFN TabICL XGBoost)

python run_pipeline.py --stage preprocess --folder "$dataset"
python run_pipeline.py --stage tune --folder "$dataset" --models "${models[@]}" --trials 25

for run in {1..5}; do
  python run_pipeline.py --stage train --folder "$dataset" --models "${models[@]}"
done

python external_evaluation/download_datasets.py
python external_evaluation/evaluate_datasets.py
python external_evaluation/validate_results.py

python run_pipeline.py --stage accumulate --folder "$dataset"
python run_pipeline.py --stage xai --folder "$dataset"
python run_pipeline.py --stage umap --folder "$dataset"
```

These three stages write manuscript result figures and source tables under the
dataset's `generated/` directory. Accumulation uses archived runs 1–5 for the
manuscript figures and writes cumulative results from additional runs under
`generated/all_runs/`. It rebuilds missing per-run evaluation tables for both
diseases. The preprocessing comparison also uses run1 archives from the ten
preprocessing configurations. XAI produces the manuscript LP and RN examples
when no selection flags are supplied. UMAP produces the manuscript four-panel
comparison from PNA run1.

Tuning selects models on validation data. Each successful training command
with an explicit model list creates one archive. Repeat the loop only in a
dataset without existing run archives. BC uses seeds 32, 42, 52, 62 and 72.
AML uses 82, 92, 102, 112 and 122. Graph sampling uses seed 32 for both.
To make an XAI plot for a particular CpG, use `--node-name` or `--node-id` and
the corresponding `--xai-group LP` or `RN`.

These stages produce the manuscript figures. The standalone
`external_evaluation/post_evaluation.py` script is available for additional
patient-classification and enrichment analyses.

#### Preprocessing benchmark across ten configurations

The macro-F1 heatmaps use the validation and held-out test scores from the
first archived run of each configuration. After completing the selected
dataset above, run one optimised training run for each of the other nine
configurations in both disease directories.

```bash
sweep=(
  data_corr_0.2_knn_n_3000_n_neg_10000
  data_corr_0.5_knn_n_3000_n_neg_10000
  data_corr_0.7_knn_n_3000_n_neg_10000
  data_corr_0.33_knn_n_500_n_neg_10000
  data_corr_0.33_knn_n_1500_n_neg_10000
  data_corr_0.33_knn_n_4500_n_neg_10000
  data_corr_0.33_knn_n_3000_n_neg_5000
  data_corr_0.33_knn_n_500_n_neg_15000
  data_corr_0.33_knn_n_1500_n_neg_15000
)
for folder in "${sweep[@]}"; do
  python run_pipeline.py --stage preprocess --folder "$folder"
  python run_pipeline.py --stage tune --folder "$folder" --models "${models[@]}" --trials 25
  python run_pipeline.py --stage train --folder "$folder" --models "${models[@]}"
done
python external_evaluation/compare_macro_f1_heatmaps.py \
  --folders "$dataset" "${sweep[@]}" --models "${models[@]}"
```

If a model cannot fit a configuration on available hardware, run the remaining
models for that configuration. The macro-F1 tables retain missing cells.

### Run from preprocessed datasets

Package these paths in `aml_inputs.tar.gz` and `bc_inputs.tar.gz` and extract
each archive from the repository root.

```text
<disease>/
  raw/
  data_corr_0.33_knn_n_3000_n_neg_10000/
    preprocessed/
  external_evaluation/
    raw/
    results/
```

Here `<disease>` is `breast_cancer_analysis` or `aml_analysis`. Keep the full
preprocessing snapshot and the matching original cohort inputs in `raw/`.
The external GEO matrices and supporting inputs go in
`external_evaluation/raw/`. Keep the exact manuscript reference TSVs and
validation reports in `external_evaluation/results/`. Prediction comparison
and XAI use the reference tables. Full accumulation also uses the raw external
matrices for patient-level plots and classification. The
[Zenodo packaging guide](Zenodo_reproducibility.md#1-inputs-to-archive) lists
the files for each disease.

From the repository root:

```bash
python reproduction/reproduce.py bc --dry-run
python reproduction/reproduce.py aml --dry-run
python reproduction/reproduce.py bc
python reproduction/reproduce.py aml
```

The runner validates restored inputs, installs relocatable configs, and trains
missing PNA runs through `run5`. It then compares predictions, accumulates
results, and runs PNA XAI and UMAP for `run1`. Add
`--models PNA GCN GraphSAGE GATv2 GraphTransformer TabPFN TabICL XGBoost` for the
eight-model benchmark on the selected dataset. To regenerate the ten-configuration
heatmap, also restore the other nine preprocessing snapshots and their
`run1` archives, or generate those runs as described above.

Use `--stage prepare` to install configs without running experiments.
Use `--stage tune --trials 25` in a checkout without archived runs to start a
new search on the restored splits. Use `--stage` to rerun an individual step.

### Reproduce the published results

Restore `generated/runs/run1/` through `run5/` for each disease before invoking
`reproduction/reproduce.py`. The current published selection contains 31 BC and 17 AML CpGs.
Fresh training can produce a different selection even with the released settings,
especially when software or hardware differs.

For an offline run, restore the external methylation, independent-cohort,
expression, and model caches before passing `--offline`. The independent GEO
matrix paths beneath the selected dataset are:

- BC: `generated/.accumulate_cache/independent/source/GSE52865_series_matrix.txt.gz`
- AML: `generated/historical_independent_classification_gse63409/source/GSE63409_series_matrix.txt.gz`

The [publish stage](#export-manuscript-figure-datasets) packages the source data
for the revision figures after their inputs are available. It uses the two
manuscript PDFs and the saved figure sources, including historical genomic
annotation snapshots.

### Verification

Temporary restore layouts for both diseases passed input validation and
stage-routing checks. The released settings matched five archived configurations
per disease, apart from the scheduled seed fields. Full retraining and
post-evaluation were not rerun as part of these documentation checks.

## Datasets

Sample counts below describe the analysis sets documented in the disease READMEs.

| Role | BC | AML |
| --- | --- | --- |
| Original methylation | [GSE66695](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66695): 80 tumors, 40 normals. | [GSE58477](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE58477): 62 AML; [GSE50660](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE50660): 464 blood controls. |
| External methylation | [GSE226569](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE226569): 694 tumors; [GSE101961](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE101961): 121 controls. | [GSE62298](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE62298): 68 AML; [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279): 656 controls. |
| Independent methylation classification | [GSE52865](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE52865), 40 breast tumors and 17 morphologically normal breast specimens; specimen-level cross-validation. | [GSE63409](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63409), 74 specimens from 15 AML donors and 5 control donors; donor-grouped cross-validation. |
| Independent expression | [TCGA-BRCA HiSeqV2 via UCSC Xena](https://xenabrowser.net/datapages/?dataset=TCGA.BRCA.sampleMap%2FHiSeqV2&host=https%3A%2F%2Ftcga.xenahubs.net): selected 775 tumors, 84 normals. | [GSE15061](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE15061): 202 AML, 69 non-leukemic marrow samples. |

Cross-cohort plots use **X = expression log2FC** and **Y = original-cohort
methylation delta beta**. BC uses a patient-blocked limma model with paired-patient
sensitivity analysis. AML uses DS records only, excluding duplicate DQN3 records
and MDS specimens, with a group-plus-study-center primary model. AML expression
coverage is 16 of 17 selected CpGs: cg07911080–PRHOXNB/URAD lacks an unambiguous
expression probe. AML expression controls are non-leukemic marrow, not necessarily
healthy volunteers.

## Downloads and reruns

Expected source files and compatible caches are reused. Missing external resources
are downloaded; UMAP-only execution uses archived local artifacts and does not
download an external cohort. Input/settings fingerprints govern reuse of model,
expression and UMAP caches. A final plot alone does not replace required sources.

Useful accumulation options:

| Option | Purpose |
| --- | --- |
| `--offline` | Require cached resources; fail if required caches are missing or incompatible. |
| `--refresh-expression` | Rebuild expression matrices and refit limma while reusing downloaded sources. |
| `--rscript /path/to/Rscript` | Choose an R installation. |
| `--dry-run` | Print the planned commands without running stages or changing outputs. |

Changing the selected UMAP run replaces displayed figures/tables while retaining
per-run coordinate caches. Training always creates a new archive. Training prints the live log path under `generated/runs/.runN-*/`. Failed
attempts keep their logs there. A completed run stores both `train.log` and
`train.utc.log` in `generated/runs/runN/logs/`. Other stages use `generated/logs/`.
New logs use an ISO 8601 UTC timestamp on each line and `START` and `END`
markers around each invocation.

## Export manuscript figure datasets

Run the `publish` stage from either disease directory after the manuscript
figure sources are available. Install that directory’s plotting requirements
first with `python -m pip install -r train_gnn/requirements-plotting.txt`.

```bash
python run_pipeline.py --stage publish --folder data_corr_0.33_knn_n_3000_n_neg_10000
```

The stage uses the two **Revision 1** manuscript PDFs in the repository root.
It writes one combined Excel workbook at the repository root under
`generated/all_figures_datasets/all_figures_datasets.xlsx`. It includes a
figure index and one worksheet per figure from Figures 2–9 and S1–S24.
The index records caption discrepancies where the published artwork uses
different counts. Exported source paths and publish logs are relative to the
repository root. The stage also writes the ten-configuration run1 macro-F1
tables and heatmaps under each dataset's
`generated/model_macro_f1_by_preprocessing/{data,plots}/`.

## Output layout

Each disease directory keeps shared reference inputs and scripts in
`external_evaluation/`. For a selected dataset, `config.yaml` describes the
pipeline settings and `preprocessed/` holds the prepared inputs. Outputs are
written under `generated/` as the corresponding stages run.

| Path under `generated/` | Contents |
| --- | --- |
| `data/`, `models/`, `plots/` | Working tables, model checkpoints, and figures |
| `runs/run<number>/` | Archived training configuration, artifacts, and logs |
| `evaluation/` | Prediction comparisons, with archived results in `run<number>/` |
| `evaluation_summary/` | Summary tables and figures across runs |
| `consensus_delta_beta/` | Five-run consensus CpG tables and Δβ figures |
| `independent_classification_gse52865/` (BC), `independent_classification_gse63409/` (AML) | Independent cohort classification results |
| `post_evaluation/` | Candidate-panel and cross-cohort follow-up reports |
| `logs/` | Pipeline stage logs |

## Interpretation

External methylation labels contribute to candidate selection, so external
patient-classification results are exploratory and selection-biased. Original
patient CV is conditional on preprocessing/feature selection already performed.
Study, tissue composition and disease status can be confounded.

Cross-cohort delta beta versus log2FC is a comparison across features, not a
matched-patient methylation–expression correlation. Annotation-based gene mapping
provides regulatory hypotheses and does not establish causation. UMAP separation
is descriptive: NIAPU and NeDBIT share graph information, and PNA is trained to
predict NIAPU classes. Clearer separation does not establish independent biological
validity.

Use the disease READMEs and generated reports/manifests for exact sample handling,
coverage, source hashes, statistical assumptions and run-specific results.

## Complete candidate CpG tables

The `accumulate` stage exports genomic-context tables for the 31
PNA-prioritised breast cancer CpG sites and 17 AML CpG sites in the published
five-run panels. Run the following commands from the repository root.

```bash
python breast_cancer_analysis/run_pipeline.py --stage accumulate --folder data_corr_0.33_knn_n_3000_n_neg_10000
python aml_analysis/run_pipeline.py --stage accumulate --folder data_corr_0.33_knn_n_3000_n_neg_10000
```

Look for these TSVs inside each dataset directory.

| Disease | Genomic-context table |
| --- | --- |
| Breast cancer | `generated/bc_genomic_context/data/BC_31_CpG_genomic_context.tsv` |
| AML | `generated/aml_genomic_context/data/AML_17_CpG_genomic_context.tsv` |

Columns: `CpG_site`, `Gene`, `Delta_beta_external`, `Delta_beta_original`, `Gene_locations`, `Island_locations`, `Chromosome`, and `CpG_coordinate_MAPINFO`. CSV/TSV additionally preserve `Gene_annotation_raw` and `Gene_locations_raw`, including repeated transcript entries. Display columns deduplicate semicolon-separated genes/regions without discarding unique memberships; their list positions should not be interpreted as gene-region pairs. Coordinates are CpG probe coordinates copied from the legacy GPL13534 annotation, not gene boundaries or newly mapped positions.

Both delta-beta columns mean disease mean beta minus healthy/control mean beta, on the beta scale (positive = hypermethylated). Original AML values use the original cohort; external AML values compare GSE62298 AML with GSE40279 healthy controls. Original BC values use GSE66695; external BC values compare GSE226569 BC with GSE101961 controls. External cases and controls come from separate studies, so these differences can include study effects.

`Gene_locations` retains all annotated gene-relative regions (TSS1500, TSS200, 5'UTR, 1stExon, Body, 3'UTR as available). Missing genes/regions are labeled `Unannotated`; missing island context is labeled `Unspecified / open sea`, without claiming that a blank annotation proves open-sea membership. Gene symbols are the original annotation symbols. No expression filtering, new candidate selection, enrichment testing, or gene-symbol remapping is performed.
