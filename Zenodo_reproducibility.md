# Zenodo archive for AML and breast cancer

This checklist covers the inputs, model outputs and publication files for the
[AML](aml_analysis/README.md) and [breast cancer](breast_cancer_analysis/README.md)
analyses. Store paths relative to the repository root in each archive.

## Prepared inputs

Paths in this table are relative to `aml_analysis/` or `breast_cancer_analysis/`.

| Required input | AML | Breast cancer |
| --- | --- | --- |
| Prepared methylation | `raw/harmonised/combined_beta.tsv.gz` and `combined_beta_cpg_gene.tsv.gz` | `raw/GSE66695_matrix_processed.txt.gz` |
| Sample metadata | `raw/harmonised/sample_metadata.tsv` | `raw/sample_metadata.tsv` |
| CpG–gene mapping | `raw/harmonised/cpg_gene_mapping.tsv` | `raw/probe_genes.csv` |
| Seeds | `raw/aml_top200_cpg_gene_delta_beta.tsv` | `raw/seed_probes.csv` |
| Probe annotation | `raw/GPL13534_probe_annotation.tsv` | `raw/GPL13534_platform.csv` |
| Preprocessed data | `data_corr_0.2_knn_n_3000_n_neg_10000/preprocessed/` | `data_corr_0.33_knn_n_3000_n_neg_10000/preprocessed/` |

Include each dataset’s `config.yaml`, SNP and cross-reactive probe lists,
preparation reports, graph tables, labels, train/validation/test splits and manifests.

## Cohorts and reference data

| Purpose | AML | Breast cancer |
| --- | --- | --- |
| Discovery methylation | GSE58477 | GSE66695 |
| External methylation | GSE124413 | TCGA-BRCA |
| Independent classification | GSE63409 | GSE52865 |
| Expression follow-up | GSE15061, GPL570 and HGNC gene symbols | TCGA-BRCA from UCSC Xena and GDC |

### [AML external evaluation](aml_analysis/external_evaluation/README.md)

Keep the following files under `aml_analysis/external_evaluation/raw/`.

- `GSE124413_series_matrix.txt.gz`
- `GSE124413_matrix_processed.csv.gz`
- `GSE63409_series_matrix.txt.gz`

Preserve the reference tables, sample manifest and binary beta cache in
`aml_analysis/external_evaluation/results/`. Include the donor assignments,
folds and out-of-fold predictions for GSE63409 with the classification results.

### [Breast cancer external evaluation](breast_cancer_analysis/external_evaluation/README.md)

Keep `TCGA-BRCA.450.gz` and `GPL13534_probe_annotation.tsv` under
`breast_cancer_analysis/external_evaluation/raw/`. Preserve the complete
`breast_cancer_analysis/external_evaluation/results/TCGA-BRCA/` directory,
including `shared_cpg_statistics.tsv`, `cpg_gene_beta_comparison.tsv`,
sample metadata and validation reports.

For offline access, retain `GSE52865_series_matrix.txt.gz` in the breast cancer
dataset’s `generated/.accumulate_cache/independent/source/` directory.

## Published results

Include the evaluation tables, prioritised CpG lists, classifier results,
expression results and benchmark scores. Preserve the annotation snapshot
`post_evaluation_support/resources/GPL13534_context.tsv.gz` and the versions
of the HGNC and Reactome resources used.

Keep the PDFs and [source workbook](publicaton_figures/Publication_Figure_Data.xlsx)
together under `publicaton_figures/`. The workbook contains 35 worksheets for
Figures 2–9 and S1–S27. Figure 1 has no worksheet.

| Supplementary figures | Content |
| --- | --- |
| S21 and S22 | Breast cancer external support at absolute Δβ thresholds of 0.20 and 0.10, respectively |
| S23–S25 | AML external support at absolute Δβ thresholds of 0.20, 0.10 and 0.30, respectively |
| S26 | Breast cancer external support at absolute Δβ ≥ 0.30 |
| S27 | Five pages of methylation distributions for all 143 prioritised breast cancer CpGs |

## Suggested Zenodo package layout

| Archive | Contents |
| --- | --- |
| `aml_inputs.tar.gz`, `bc_inputs.tar.gz` | Prepared inputs, dataset configurations and external references for each disease |
| `model_outputs.tar.gz` | Model configurations, checkpoints, predictions, labels, node IDs, embeddings and metrics for both diseases |
| `published_results.tar.gz` | Tables, figures, source workbook and versioned reference resources |
| `source_and_environment.tar.gz` | Source code, documentation and Python and R environment specifications |

## Release checks

- Record the source commit and the accession or URL of each public dataset.
- Include a manifest with repository-relative paths and SHA-256 checksums for each archive.
- Verify the extracted files against the manifests in a clean checkout.
- Check that each workbook tab links to the corresponding PDF and that S27 includes all five pages.
- For an offline release, verify the independent cohort and expression caches and the TabPFN and TabICL checkpoints.
