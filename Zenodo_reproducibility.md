# Zenodo reproducibility for AML and breast cancer

Archive the prepared inputs for retraining and the five published runs for
reproducing the reported CpG selections. Follow the
[README reproduction instructions](README.md#reproducibility) after extraction.

## 1. Inputs to archive

| Required input | AML | Breast cancer |
| --- | --- | --- |
| Prepared methylation | `raw/harmonised/combined_beta.tsv.gz` and `combined_beta_cpg_gene.tsv.gz` | `raw/GSE66695_matrix_processed.txt.gz` |
| Sample metadata | `raw/harmonised/sample_metadata.tsv` | `raw/sample_metadata.tsv` |
| CpG–gene mapping | `raw/harmonised/cpg_gene_mapping.tsv` | `raw/probe_genes.csv` |
| Seeds | `raw/aml_top200_cpg_gene_delta_beta.tsv` | `raw/seed_probes.csv` |
| Probe annotation | `raw/GPL13534_probe_annotation.tsv` | `raw/GPL13534_platform.csv` |

For each disease, also keep the SNP and cross-reactive probe lists, preparation
reports, and the complete `data_corr_0.33_knn_n_3000_n_neg_10000/preprocessed/`
directory. The preprocessing snapshot includes the graph tables, labels,
train/validation/test splits, and manifests.

### AML external methylation reference

Include `aml_analysis/external_evaluation/results/` in `aml_inputs.tar.gz`.
Preserve that repository-relative path when extracting the archive. Keep the
exact `shared_cpg_statistics.tsv` and `cpg_gene_beta_comparison.tsv` used for the
manuscript, together with the GSE40279 and GSE62298 sample lists,
`analysis_report.json`, and `validation_report.json`. Prediction comparison,
XAI, and the Δβ figures use these reference tables.

Include the following matrices in `aml_inputs.tar.gz` under
`aml_analysis/external_evaluation/raw/`:

- `GSE40279_series_matrix.txt.gz`
- `GSE62298_series_matrix.txt.gz`

Keep their download metadata alongside them. Full accumulation reads these
matrices for patient-level plots and classification.

### Breast cancer external methylation reference

The current pipeline uses **GSE69914** for external CpG prioritisation. For
current runs, include `GSE69914_series_matrix.txt.gz` under
`breast_cancer_analysis/external_evaluation/raw/` and the complete
`breast_cancer_analysis/external_evaluation/results/GSE69914/` directory.
The historical files listed below support reproduction of the original
manuscript results with the original release.


Include `breast_cancer_analysis/external_evaluation/results/` in
`bc_inputs.tar.gz` at that repository-relative path. Keep the manuscript
versions of `shared_cpg_statistics.tsv` and `cpg_gene_beta_comparison.tsv`,
along with the cohort statistics, sample metadata, and validation reports.

Include these four files in `bc_inputs.tar.gz` under
`breast_cancer_analysis/external_evaluation/raw/`:

- `GSE101961_series_matrix.txt.gz`
- `GSE226569_series_matrix.txt.gz`
- `GSE226569_Methy_ProcessedMatrix.csv.gz`
- `GPL13534_probe_annotation.tsv`

Keep the download manifest alongside these inputs. The GSE237036 files in the
same folder belong to the historical PBMC audit.

### Shared genomic annotation

Include `post_evaluation_support/resources/GPL13534_context.tsv.gz` once in
`published_results.tar.gz`, preserving its repository-relative path. Both
diseases use this snapshot to annotate CpGs in the genomic-context figures.
The two `fixed_*_CpGs.tsv` files are optional references for fixed-panel checks.
The manuscript pipeline selects its panels from the five published runs.

## 2. Public data to download

| Purpose | AML | Breast cancer |
| --- | --- | --- |
| Original methylation sources | GSE58477, GSE50660 | GSE66695 |
| External methylation comparison | GSE62298, GSE40279 | GSE69914 (current); GSE226569 and GSE101961 (historical) |
| Independent classification | GSE63409 | GSE52865 |
| Expression follow-up | GSE15061 and GPL570 | TCGA-BRCA from UCSC Xena and GDC |

Keep the accession or URL for each download. The pipeline can also download the
TabPFN and TabICL checkpoints and verify their hashes. Retain the source caches
at the expected paths if offering an offline package.

## 3. Published runs and results

Keep `generated/runs/run1/` through `run5/` for each disease, including run
configs, checkpoints, predictions, labels, node IDs, embeddings, and metrics.
Include all models that support the reported benchmarks.

Keep the evaluation tables, published CpG lists, classifier and expression
results, and final figures. Preserve the exact annotation, HGNC mapping, and
Reactome resources used. The published runs recover the 17 AML and 31 BC CpG
selections. Fresh tuning or training can yield different selections.

## 4. Release checks

- Preserve directory paths during extraction, especially `raw/harmonised/`.
- Record the source commit, Python and R environments, and file checksums.
- Test extraction and the README commands in a clean checkout. For an offline
  release, verify that each stage can find its expected GEO, expression, and
  model caches.

## 5. Suggested Zenodo package layout

| Archive | Contents |
| --- | --- |
| `bc_inputs.tar.gz`, `aml_inputs.tar.gz` | Each disease's `raw/` and complete dataset `preprocessed/`, plus `external_evaluation/raw/` and `external_evaluation/results/` at their disease-relative paths |
| `bc_published_runs.tar.gz`, `aml_published_runs.tar.gz` | Each disease's five published run archives |
| `published_results.tar.gz` | Reported tables, figures, and versioned reference resources |
| `source_and_environment.tar.gz` | Code, configurations, dependencies, and reproduction instructions |

Store paths relative to the repository root in each archive. Include a manifest
with file paths and SHA-256 checksums. Use a separate archive for additional offline caches, such as independent
cohort data, expression data, and model checkpoints.
