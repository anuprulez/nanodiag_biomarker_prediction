# Breast cancer analysis

## Datasets needed to reproduce the analysis

Paths below are relative to `breast_cancer_analysis/` unless stated otherwise.
The manuscript configuration is `data_corr_0.33_knn_n_3000_n_neg_10000/`.

| Dataset or reference | Used for | Files and location |
| --- | --- | --- |
| [GSE66695](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66695), Illumina 450K breast tissue with 80 tumor and 40 normal samples | Graph preprocessing, training, and original-cohort methylation comparisons | `raw/GSE66695_matrix_processed.txt.gz`, `raw/sample_metadata.tsv`, `raw/probe_genes.csv`, `raw/GPL13534_platform.csv`, `raw/seed_probes.csv`, `raw/cross_reactive_probes.csv`, and `raw/snp_7998probes.vh20151030.txt`. The analysis uses the released MeinteR seed list and probe filters. |
| [TCGA-BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA) | Active external methylation reference and CpG prioritisation | `TCGA-BRCA.450.gz` and `GPL13534_probe_annotation.tsv` under `external_evaluation/raw/`. The comparison uses 98 solid tissue normal and 785 primary tumor samples. |
| TCGA-BRCA external reference tables | Prediction comparisons, aggregation, and XAI neighbor comparisons | `external_evaluation/results/TCGA-BRCA/`, including `shared_cpg_statistics.tsv` and `cpg_gene_beta_comparison.tsv`. See [reference data](external_evaluation/README.md#reference-data). |
| [GSE52865](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE52865) | Independent breast tissue classification in the full PNA accumulation | `GSE52865_series_matrix.txt.gz` under the dataset's `generated/.accumulate_cache/independent/source/`. |
| TCGA-BRCA | Expression follow-up in the full PNA accumulation | The pipeline uses UCSC Xena's `TCGA.BRCA.sampleMap/HiSeqV2` RNA-seq and `TCGA.BRCA.sampleMap/BRCA_clinicalMatrix` data, plus GDC Xena's `TCGA-BRCA.methylation450.tsv` for sample matching. The released expression cache is under the dataset's `generated/.accumulate_cache/expression/`. |
| GPL13534 genomic-context snapshot | Genomic annotation of selected CpGs | `post_evaluation_support/resources/GPL13534_context.tsv.gz` relative to the repository root. |

## Find your results

In the dataset's `generated/` folder:

| Where | What you'll find |
| --- | --- |
| `consensus_delta_beta/` | PNA candidate comparisons and the seeds-versus-prioritised plot |
| `independent_classification_GSE52865/plots/` | GSE52865 independent test confusion matrices for Figure 8 |
| `xai/` and `umap/` | Node explanations and embedding plots |

See [external evaluation](external_evaluation/README.md) for cohort details.

### PNA UMAP for Figure 3

Panels A–C use held-out NIAPU labels. Panel D uses PNA predictions and the penultimate classifier activations after GELU. The quality scores use each panel’s displayed labels, so differences between B and D reflect both the features and the labels. The table `data/niapu_umap_coordinates.tsv` contains one row per panel and node with NIAPU labels, predictions and coordinates. The table `data/niapu_umap_quality.tsv` contains one row per panel with separation and neighbourhood preservation metrics.
