# Breast cancer analysis

Start with the [repository run guide](../README.md) for setup, training and
figure generation. The [Zenodo checklist](../Zenodo_reproducibility.md) lists
the prepared inputs and where to put them.

## Datasets needed to reproduce the analysis

Paths below are relative to `breast_cancer_analysis/` unless stated otherwise.
The manuscript configuration is `data_corr_0.33_knn_n_3000_n_neg_10000/`.

| Dataset or reference | Used for | Files and location |
| --- | --- | --- |
| [GSE66695](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66695), Illumina 450K breast tissue with 80 tumor and 40 normal samples | Graph preprocessing, training, and original-cohort methylation comparisons | `raw/GSE66695_matrix_processed.txt.gz`, `raw/sample_metadata.tsv`, `raw/probe_genes.csv`, `raw/GPL13534_platform.csv`, `raw/seed_probes.csv`, `raw/cross_reactive_probes.csv`, and `raw/snp_7998probes.vh20151030.txt`. Use the released MeinteR seed list and probe filters. |
| [GSE226569](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE226569) breast tumors and [GSE101961](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE101961) cancer-free breast controls | External methylation reference and patient-level analyses in `--stage accumulate` | Under `external_evaluation/raw/`, keep `GSE226569_series_matrix.txt.gz` (sample metadata), `GSE226569_Methy_ProcessedMatrix.csv.gz` (beta values and detection p-values), `GSE101961_series_matrix.txt.gz` (control beta values and metadata), and `GPL13534_probe_annotation.tsv`. |
| Released external methylation reference | `--stage compare-predictions`, `--stage accumulate`, and XAI neighbor comparisons | Restore `external_evaluation/results/`, including `shared_cpg_statistics.tsv` and `cpg_gene_beta_comparison.tsv`. See [how to rebuild the reference](external_evaluation/README.md#build-the-reference). |
| [GSE52865](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE52865) | Independent breast tissue classification in the full PNA accumulation | The pipeline downloads the Series Matrix when run online. For offline use, restore `GSE52865_series_matrix.txt.gz` under the dataset's `generated/.accumulate_cache/independent/source/`. |
| TCGA-BRCA | Expression follow-up in the full PNA accumulation | The pipeline uses UCSC Xena's `TCGA.BRCA.sampleMap/HiSeqV2` RNA-seq and `TCGA.BRCA.sampleMap/BRCA_clinicalMatrix` data, plus GDC Xena's `TCGA-BRCA.methylation450.tsv` for sample matching. For offline use, restore the released expression cache under the dataset's `generated/.accumulate_cache/expression/`. |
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
first restore the two probe exclusion lists in `raw/`. The preparation script
also reads a tab-separated seed list with a `probeID` column before rebuilding
the MeinteR seeds. Supply the original seed list as `raw/seed_probes.csv` or
pass its path with `--seed-ids`.

Run from the repository root. The preparation script downloads the original
GSE66695 Series Matrix and the pinned MeinteR sample annotation if needed.
Build in a separate directory so the script can copy the probe exclusion
files from `raw/`.

```bash
(
  cd breast_cancer_analysis &&
  python external_evaluation/download_datasets.py &&
  python preprocess_raw_data/prepare_gse66695.py --output-dir raw/GSE66695 &&
  cp -a raw/GSE66695/. raw/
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
| `independent_external_cohort/plots/` | GSE52865 cross-validation figure |
| `xai/` and `umap/` | Node explanations and embedding plots |

See [external evaluation](external_evaluation/README.md) for cohort details.
