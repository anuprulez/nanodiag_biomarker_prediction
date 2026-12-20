# AML analysis

Start with the [repository run guide](../README.md) for setup, training and
figure generation. The [Zenodo checklist](../Zenodo_reproducibility.md) lists
the prepared inputs and where to put them.

## Datasets needed to reproduce the analysis

Paths below are relative to `aml_analysis/` unless stated otherwise.
The manuscript configuration is `data_corr_0.33_knn_n_3000_n_neg_10000/`.

| Dataset or reference | Used for | Files and location |
| --- | --- | --- |
| [GSE58477](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE58477) AML samples and [GSE50660](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE50660) controls | Graph preprocessing, training, and original-cohort methylation comparisons | Restore `combined_beta.tsv.gz`, `combined_beta_cpg_gene.tsv.gz`, `sample_metadata.tsv`, and `cpg_gene_mapping.tsv` under `raw/harmonised/`. To rebuild those files, the downloader saves the GEO Series Matrices under `raw/raw/`. |
| GPL13534 annotation, AML seed CpGs, and probe exclusions | Graph preprocessing and seed selection | Under `raw/`, restore `GPL13534_probe_annotation.tsv`, `aml_top200_cpg_gene_delta_beta.tsv`, `cross_reactive_probes.csv`, and `snp_7998probes.vh20151030.txt`. The released seed list contains the top 100 hypermethylated and top 100 hypomethylated CpGs selected from the original cohorts. |
| [GSE62298](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE62298) AML samples and [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279) controls | External methylation reference and patient-level analyses in `--stage accumulate` | Keep `GSE62298_series_matrix.txt.gz` and `GSE40279_series_matrix.txt.gz` under `external_evaluation/raw/`. |
| Released external methylation reference | `--stage compare-predictions`, `--stage accumulate`, and XAI neighbor comparisons | Restore `external_evaluation/results/`, including `shared_cpg_statistics.tsv` and `cpg_gene_beta_comparison.tsv`. See [how to rebuild the reference](external_evaluation/README.md#build-the-reference). |
| [GSE63409](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63409) | Independent AML classification in the full PNA accumulation | The pipeline downloads the Series Matrix when run online. For offline use, restore `GSE63409_series_matrix.txt.gz` under the dataset's `generated/historical_independent_classification_gse63409/source/`. |
| [GSE15061](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE15061), [GPL570](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570), and HGNC gene symbols | Expression follow-up in the full PNA accumulation | For offline use, restore `GSE15061_series_matrix.txt.gz`, `GPL570_probe_annotation.tsv`, and `HGNC_complete_set.tsv` under the dataset's `generated/.accumulate_cache/expression/methylation_expression/cross_cohort_comparison/source/`. |
| GPL13534 genomic-context snapshot | Genomic annotation of selected CpGs | Restore `post_evaluation_support/resources/GPL13534_context.tsv.gz` relative to the repository root. |

To reproduce the published figures, also restore the manuscript dataset's
complete `preprocessed/` directory, released configuration, and
`generated/runs/run1/` through `run5/`. Keep the archived checkpoints,
predictions, embeddings, metrics, and run metadata. Fresh training can produce
a different CpG panel. The preprocessing benchmark also uses the first run
from each of the [ten benchmark configurations](../README.md#preprocessing-benchmark).
For offline classification, restore the TabPFN and TabICL checkpoints as well.

## Prepare the original cohort from GEO

Skip this step if you restored the prepared `raw/` files. To rebuild them,
first restore the two probe exclusion lists in `raw/` and provide either
`raw/GPL13534_probe_annotation.tsv` or `raw/GPL13534_family.soft.gz`.
The commands download the discovery cohorts, harmonise their beta matrices,
add CpG–gene annotations, and rebuild the AML seed list.

Run from the repository root:

```bash
(
  cd aml_analysis &&
  python preprocess_raw_data/download_geo_datasets.py &&
  python preprocess_raw_data/harmonise_geo_datasets.py &&
  python preprocess_raw_data/annotate_combined_beta.py --apply &&
  python preprocess_raw_data/select_aml_differential_cpgs.py
)
```

Then follow [Train from scratch](../README.md#train-from-scratch), or restore
the released runs and go straight to [Generate figures](../README.md#3-generate-figures).

## Find your results

In the dataset's `generated/` folder:

| Where | What you'll find |
| --- | --- |
| `runs/` | Archived models, prediction files and training logs |
| `consensus_delta_beta/` | PNA candidate comparisons and the seeds-versus-prioritised plot |
| `independent_external_cohort/plots/` | GSE63409 cross-validation figure |
| `xai/` and `umap/` | Node explanations and embedding plots |

See [external evaluation](external_evaluation/README.md) for cohort details.
