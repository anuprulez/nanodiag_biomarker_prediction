# Breast cancer analysis

Start with the [repository run guide](../README.md) for setup, training and
figure generation.

## Datasets needed to reproduce the analysis

Paths below are relative to `breast_cancer_analysis/` unless stated otherwise.
The manuscript configuration is `data_corr_0.33_knn_n_3000_n_neg_10000/`.

| Dataset or reference | Used for | Files and location |
| --- | --- | --- |
| [GSE66695](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66695), Illumina 450K breast tissue with 80 tumor and 40 normal samples | Graph preprocessing, training, and original-cohort methylation comparisons | `raw/GSE66695_matrix_processed.txt.gz`, `raw/sample_metadata.tsv`, `raw/probe_genes.csv`, `raw/GPL13534_platform.csv`, `raw/seed_probes.csv`, `raw/cross_reactive_probes.csv`, and `raw/snp_7998probes.vh20151030.txt`. Use the released MeinteR seed list and probe filters. |
| [TCGA-BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA) | Active external methylation reference and CpG prioritisation | Keep `TCGA-BRCA.450.gz` and `GPL13534_probe_annotation.tsv` under `external_evaluation/raw/`. The comparison uses 98 solid tissue normal and 785 primary tumor samples. |
| TCGA-BRCA external reference tables | `--stage compare-predictions`, `--stage accumulate`, and XAI neighbor comparisons | Build or restore `external_evaluation/results/TCGA-BRCA/`, including `shared_cpg_statistics.tsv` and `cpg_gene_beta_comparison.tsv`. See [how to build the reference](external_evaluation/README.md#build-the-reference). |
| [GSE52865](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE52865) | Independent breast tissue classification in the full PNA accumulation | The pipeline downloads the Series Matrix when run online. For offline use, restore `GSE52865_series_matrix.txt.gz` under the dataset's `generated/.accumulate_cache/independent/source/`. |
| TCGA-BRCA | Expression follow-up in the full PNA accumulation | The pipeline uses UCSC Xena's `TCGA.BRCA.sampleMap/HiSeqV2` RNA-seq and `TCGA.BRCA.sampleMap/BRCA_clinicalMatrix` data, plus GDC Xena's `TCGA-BRCA.methylation450.tsv` for sample matching. For offline use, restore the released expression cache under the dataset's `generated/.accumulate_cache/expression/`. |
| GPL13534 genomic-context snapshot | Genomic annotation of selected CpGs | Restore `post_evaluation_support/resources/GPL13534_context.tsv.gz` relative to the repository root. |

To reproduce the published figures, also restore the manuscript dataset's
complete `preprocessed/` directory, released configuration, and
`generated/runs/run1/` through `run5/`. Keep the archived checkpoints,
predictions, embeddings, metrics, and run metadata. Fresh training can produce
a different CpG panel. See the [preprocessing benchmark](../README.md#preprocessing-benchmark) for the comparison across configurations.
For offline classification, restore the TabPFN and TabICL checkpoints as well.

## Prepare the original cohort from GEO

Skip this step if you restored the prepared `raw/` files. To rebuild them,
first restore the two probe exclusion lists in `raw/`. The preparation script
also reads a tab-separated seed list with a `probeID` column before rebuilding
the MeinteR seeds. Supply the original seed list as `raw/seed_probes.csv` or
pass its path with `--seed-ids`.

Run from the repository root. The preparation script downloads the original
GSE66695 Series Matrix and the pinned MeinteR sample annotation if needed.
The script builds in `raw/GSE66695/`. The final copy replaces matching files in `raw/`, so use a fresh workspace for regeneration.

```bash
(
  cd breast_cancer_analysis &&
  python external_evaluation/download_datasets.py &&
  python preprocess_raw_data/prepare_gse66695.py --output-dir raw/GSE66695 &&
  python preprocess_raw_data/validate_gse66695_inputs.py &&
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
| `independent_classification_GSE52865/plots/` | GSE52865 independent test confusion matrices for Figure 8 |
| `xai/` and `umap/` | Node explanations and embedding plots |

See [external evaluation](external_evaluation/README.md) for cohort details.

### PNA UMAP for Figure 3

Run from the breast cancer analysis directory.

```bash
python run_pipeline.py --stage umap --folder data_corr_0.33_knn_n_3000_n_neg_10000 --run run1 --model PNA
```

Panels A–C use held-out NIAPU labels. Panel D uses PNA predictions and the penultimate classifier activations after GELU. The quality scores use each panel’s displayed labels, so differences between B and D reflect both the features and the labels. The stage checks the classifier output against archived predictions before fitting UMAP. Under `generated/umap/run1/PNA/`, the figure is in `plots/niapu_umap_comparison.pdf`. The table `data/niapu_umap_coordinates.tsv` contains one row per panel and node with NIAPU labels, predictions and coordinates. The table `data/niapu_umap_quality.tsv` contains one row per panel with separation and neighbourhood preservation metrics.
