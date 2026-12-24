# GSE124413 prioritisation and GSE63409 independent classification

GSE58477 supplies both discovery groups. The external reference uses 459 pretreatment childhood AML samples and 41 healthy marrow samples from [GSE124413](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124413). The EPIC array and discovery 450K array have different probe coverage. Comparisons use matching CpG IDs.

Align the processed matrix to the series metadata by sample identifier. Compute AML minus healthy mean beta, Welch P values and Benjamini–Hochberg FDR across testable probes in the 863,904-row reference before intersecting with candidate lists. Primary support requires external |Δβ| ≥ 0.20, P < 0.01, FDR < 0.01 and concordant nonzero effects. GSE124413 supplies the panel selection statistics. Classifier fitting uses GSE63409 training folds only. GSE15061 provides separate gene expression evidence.

The reference files are `GSE124413_series_matrix.txt.gz` and `GSE124413_matrix_processed.csv.gz` under `external_evaluation/raw/`. The reference tables, sample manifest and binary beta cache live under `external_evaluation/results/`. Expression follow-up also requires the GSE15061 cache and R with limma.

For the GSE124413 support plots, use the `intersection_ge_0.20` tables for S23, `intersection_ge_0.10` for S24 and `intersection_ge_0.30` for S25 in `generated/consensus_delta_beta/data/`.

The combined report is `generated/reports/GSE124413_complete_external_validation.pdf` within the dataset folder. The `consensus_delta_beta` directory includes the primary plot and measurable-rank sensitivity panels at 0.10, 0.20 and 0.30. See [methods](METHODS.md) for the comparison statistics.

## Donor-grouped classification in GSE63409

The classifier panel contains non-seed CpGs consistently classified as likely positive by PNA in GSE58477. The fixed panel comes from `generated/consensus_delta_beta/data/screen.tsv` after applying the primary |Δβ| ≥ 0.20, P < 0.01, FDR < 0.01 and concordant nonzero direction criteria. GSE63409 labels never select features. All four classifiers use five-fold stratified cross-validation within GSE63409. All specimens from a donor stay in the same fold. The classification threshold is 0.5. Imputation uses the corresponding training medians. Metrics count 44 AML and 30 normal cell-fraction specimens from 15 AML and five normal donors. Donors contribute multiple fractions and cell composition differs across groups.

The classification input is the `GSE63409_series_matrix.txt.gz` file in `external_evaluation/raw/`. Outputs go to `generated/independent_classification/`.

The GSE63409 figures use out-of-fold predictions. The expression figures use limma results.
