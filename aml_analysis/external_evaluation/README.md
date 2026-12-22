# AML external validation with GSE124413

GSE58477 supplies both discovery groups. The external reference uses 459 pretreatment childhood AML samples and 41 healthy marrow samples from [GSE124413](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124413). The EPIC array and discovery 450K array have different probe coverage. Comparisons use matching CpG IDs.

Align the processed matrix to the series metadata by sample identifier. Compute AML minus healthy mean beta, Welch P values and Benjamini–Hochberg FDR across testable probes in the 863,904-row reference before intersecting with candidate lists. Primary support requires external |Δβ| ≥ 0.20, P < 0.01, FDR < 0.01 and concordant nonzero effects. GSE124413 supplies the panel selection statistics. Classifier fitting uses GSE63409 training folds only. GSE15061 provides separate gene expression evidence.

## Rebuild from archived predictions

From `aml_analysis/` with the five archived runs available, run

```bash
python run_pipeline.py --stage accumulate --folder data_corr_0.33_knn_n_3000_n_neg_10000
```

Add `--offline` to use cached inputs. Keep `GSE124413_series_matrix.txt.gz` and `GSE124413_matrix_processed.csv.gz` under `external_evaluation/raw/`. The reference tables, sample manifest and binary beta cache live under `external_evaluation/results/`. Expression follow-up also requires the GSE15061 cache and R with limma.

The combined report is `generated/GSE124413/GSE124413_complete_external_validation.pdf` within the dataset folder. The `consensus_delta_beta` directory includes the primary plot and measurable-rank sensitivity panels at 0.10, 0.20 and 0.30. See [methods](METHODS.md) for the comparison statistics.

## Independent patient classification

The classifier panel contains non-seed CpGs called likely positive by PNA in all five GSE58477 runs. The fixed panel comes from `generated/GSE124413/screen.tsv` after applying the primary |Δβ| ≥ 0.20, P < 0.01, FDR < 0.01 and concordant nonzero direction criteria. GSE63409 labels never select features. All four classifiers use five-fold stratified cross-validation within GSE63409. All specimens from a donor stay in the same fold. The classification threshold is 0.5. Imputation uses the corresponding training medians. Metrics count 44 AML and 30 normal cell-fraction specimens from 15 AML and five normal donors. Donors contribute multiple fractions and cell composition differs across groups.

The full accumulation includes classification. To rerun it separately from `aml_analysis/`, use

```bash
python external_evaluation/independent_classification.py --folder data_corr_0.33_knn_n_3000_n_neg_10000
```

Offline classification also requires the `GSE63409_series_matrix.txt.gz` file in `external_evaluation/raw/`. Outputs go to `generated/independent_classification_gse63409/`.
