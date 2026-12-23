# GSE124413 prioritisation and GSE63409 independent classification

From the AML directory, regenerate outputs from five archived discovery runs and refit the four classifiers with

```bash
python external_evaluation/rebuild_aml.py --folder data_corr_0.2_knn_n_3000_n_neg_10000 all
```

The stages are `training`, `tables`, `report`, `classify` and `comparisons`.
The report stage uses verified expression results under `generated/.accumulate_cache/expression`.
All results live directly in the corresponding analysis folders under `generated/`.

GSE58477 supplies both discovery groups. The external reference uses 459 pretreatment childhood AML samples and 41 healthy marrow samples from [GSE124413](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124413). The EPIC array and discovery 450K array have different probe coverage. Comparisons use matching CpG IDs.

Align the processed matrix to the series metadata by sample identifier. Compute AML minus healthy mean beta, Welch P values and Benjamini–Hochberg FDR across testable probes in the 863,904-row reference before intersecting with candidate lists. Primary support requires external |Δβ| ≥ 0.20, P < 0.01, FDR < 0.01 and concordant nonzero effects. GSE124413 supplies the panel selection statistics. Classifier fitting uses GSE63409 training folds only. GSE15061 provides separate gene expression evidence.

## Rebuild from archived predictions

From `aml_analysis/` with the five archived runs available, run

```bash
python run_pipeline.py --stage accumulate --folder data_corr_0.2_knn_n_3000_n_neg_10000
```

Add `--offline` to use cached inputs. Keep `GSE124413_series_matrix.txt.gz` and `GSE124413_matrix_processed.csv.gz` under `external_evaluation/raw/`. The reference tables, sample manifest and binary beta cache live under `external_evaluation/results/`. Expression follow-up also requires the GSE15061 cache and R with limma.

For the GSE124413 support plots, use the `intersection_ge_0.20` tables for S24, `intersection_ge_0.10` for S25 and `intersection_ge_0.30` for S26 in `generated/consensus_delta_beta/data/`.

The combined report is `generated/reports/GSE124413_complete_external_validation.pdf` within the dataset folder. The `consensus_delta_beta` directory includes the primary plot and measurable-rank sensitivity panels at 0.10, 0.20 and 0.30. See [methods](METHODS.md) for the comparison statistics.

## Donor-grouped classification in GSE63409

The classifier panel contains non-seed CpGs called likely positive by PNA in all five GSE58477 runs. The fixed panel comes from `generated/consensus_delta_beta/data/screen.tsv` after applying the primary |Δβ| ≥ 0.20, P < 0.01, FDR < 0.01 and concordant nonzero direction criteria. GSE63409 labels never select features. All four classifiers use five-fold stratified cross-validation within GSE63409. All specimens from a donor stay in the same fold. The classification threshold is 0.5. Imputation uses the corresponding training medians. Metrics count 44 AML and 30 normal cell-fraction specimens from 15 AML and five normal donors. Donors contribute multiple fractions and cell composition differs across groups.

The full accumulation includes classification. To rerun it separately from `aml_analysis/`, use

```bash
python external_evaluation/independent_classification.py --folder data_corr_0.2_knn_n_3000_n_neg_10000
```

Offline classification also requires the `GSE63409_series_matrix.txt.gz` file in `external_evaluation/raw/`. Outputs go to `generated/independent_classification/`.

## Regenerate the archived figures

From the AML analysis directory, use the trusted local archives for runs 1–5.

```bash
python external_evaluation/accumulate_runs.py --replot --offline \
  --config data_corr_0.2_knn_n_3000_n_neg_10000/config.yaml
```

This rewrites the run plots and their existing flat copies, then rebuilds the
aggregate figures and reports. The last run supplies the flat copy when names
coincide. GSE124413 determines the prioritised panel. The GSE63409 figures
reuse out-of-fold predictions after checking the panel, sample IDs, donor
assignments and folds. The expression figures use the archived limma results
after checksum verification. This command does not refit classifiers.

## Local dependencies for archived evaluation

Keep the following paths relative to `aml_analysis/` when moving the evaluation scripts.

| Purpose | Files |
| --- | --- |
| Resolve dataset configs, seed inputs, output paths and runs | `pipeline_support/__init__.py`, `dataset_configs.py`, `preprocessing_grid.py`, `seed_inputs.py`, `artifact_layout.py`, `training_runs.py` in the same package |
| Read model settings and regenerate archived plots | `train_gnn/model_settings.py`, `plot_aggregations.py`, `plot_gnn.py`, `replot_run.py`, `accuracy_composites.py`, `umap_composites.py` in the same directory |
| Launch pipeline stages and compare folder overlap | `run_pipeline.py`, `pipeline_support/stage_reset.py` and the selected configuration under `config/` |
| Rebuild panels and reports | Dataset `config.yaml`, its referenced inputs and seed files, five run archives, generated tables and expression cache, plus the reference files described above |

Keep the sibling package `../post_evaluation_support/` and its resources. Its figure publisher can invoke `compare_macro_f1_heatmaps.py` across multiple dataset folders. The implementation of the primary rebuild also imports `switched.py` for shared functions.

Preprocessing, tuning, training and XAI have additional dependencies in `preprocess_raw_data/`, `pipeline_support/` and `train_gnn/`. Those stages are only needed when regenerating their inputs or outputs.
