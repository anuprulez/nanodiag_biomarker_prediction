# AML analysis

Start with the [repository run guide](../README.md) for setup, training and
figure generation. The [Zenodo checklist](../Zenodo_reproducibility.md) lists
the prepared inputs and where to put them.

## Historical inputs for manuscript reproduction

Paths below are relative to `aml_analysis/` unless stated otherwise.
The manuscript configuration is `data_corr_0.33_knn_n_3000_n_neg_10000/`.

| Dataset or reference | Used for | Files and location |
| --- | --- | --- |
| [GSE58477](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE58477) AML samples and controls | Graph preprocessing, training, and original-cohort methylation comparisons | Restore `combined_beta.tsv.gz`, `combined_beta_cpg_gene.tsv.gz`, `sample_metadata.tsv`, and `cpg_gene_mapping.tsv` under `raw/harmonised/`. To rebuild those files, the downloader saves the GEO Series Matrices under `raw/raw/`. |
| GPL13534 annotation, AML seed CpGs, and probe exclusions | Graph preprocessing and seed selection | Under `raw/`, restore `GPL13534_probe_annotation.tsv`, `aml_top200_cpg_gene_delta_beta.tsv`, `cross_reactive_probes.csv`, and `snp_7998probes.vh20151030.txt`. The released seed list contains the top 100 hypermethylated and top 100 hypomethylated CpGs selected from the original cohorts. |
| [GSE124413](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124413) | External methylation, XAI and patient-level analyses | 459 childhood AML samples and 41 healthy marrow samples. See [reference preparation](external_evaluation/README.md). |
| GSE63409 | Independent 450K classification | 74 specimens from 15 AML and 5 normal donors. |
| [GSE15061](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE15061), [GPL570](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570), and HGNC gene symbols | Expression follow-up in the full PNA accumulation | For offline use, restore `GSE15061_series_matrix.txt.gz`, `GPL570_probe_annotation.tsv`, and `HGNC_complete_set.tsv` under the dataset's `generated/.accumulate_cache/expression/methylation_expression/cross_cohort_comparison/source/`. |
| GPL13534 genomic-context snapshot | Genomic annotation of selected CpGs | Restore `post_evaluation_support/resources/GPL13534_context.tsv.gz` relative to the repository root. |

To reproduce the published figures, also restore the manuscript dataset's
complete `preprocessed/` directory, released configuration, and
`generated/runs/run1/` through `run5/`. Keep the archived checkpoints,
predictions, embeddings, metrics, and run metadata. Fresh training can produce
a different CpG panel. The preprocessing benchmark also uses the first run
from each of the [ten benchmark configurations](../README.md#preprocessing-benchmark).
For offline classification, restore the TabPFN and TabICL checkpoints as well.

## Preprocess GSE58477 alone

From `aml_analysis/`, run `python run_pipeline.py --stage preprocess --folder GSE58477/data_corr_0.33_knn_n_3000_n_neg_10000` with the project environment active.
Provide the GPL13534 annotation cache or SOFT file and both probe exclusion lists in `raw/`.
The script downloads or verifies the cached GSE58477 matrix and rebuilds the
harmonised files and seeds in `raw/`. It compares 62 leukemic blast samples with
10 normal bone marrow progenitor samples, ranking gene-annotated CpGs by AML
minus control mean beta after control stability filtering. It selects 100 sites
per direction before graph probe exclusions. It rebuilds and validates the graph
in `GSE58477/data_corr_0.33_knn_n_3000_n_neg_10000/`. The 72 samples and four
graph features give 76 input features. The released two-cohort checkpoints
have incompatible dimensions.


For each split, preprocessing passes the largest connected component with
at least one seed and four unlabeled nodes to NeDBIT. Equal-size components
are ordered by their smallest feature name. The split manifest includes
excluded features. Use `preprocessed/preprocessing_validation.json` for the
actual node and label counts. Older results may use different components.

## Find your results

In the dataset's `generated/` folder:

| Where | What you'll find |
| --- | --- |
| `runs/` | Archived models, prediction files and training logs |
| `consensus_delta_beta/` | PNA candidate comparisons and the seeds-versus-prioritised plot |
| `reports/GSE124413_complete_external_validation.pdf` | Combined external validation report |
| `xai/` and `umap/` | Node explanations and embedding plots |

See [external evaluation](external_evaluation/README.md) for cohort details.

### PNA UMAP

Run from the AML analysis directory.

```bash
python run_pipeline.py --stage umap --folder data_corr_0.2_knn_n_3000_n_neg_10000 --run run1 --model PNA
```

Panels A–C use held-out NIAPU labels. Panel D uses PNA predictions and the penultimate classifier activations after GELU. The quality scores use each panel’s displayed labels, so differences between B and D reflect both the features and the labels. The stage checks the classifier output against archived predictions before fitting UMAP. Under `generated/umap/run1/PNA/`, the figure is in `plots/niapu_umap_comparison.pdf`. The table `data/niapu_umap_coordinates.tsv` contains one row per panel and node with NIAPU labels, predictions and coordinates. The table `data/niapu_umap_quality.tsv` contains one row per panel with separation and neighbourhood preservation metrics.
