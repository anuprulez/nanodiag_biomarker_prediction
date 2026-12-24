# Breast cancer external evaluation

**TCGA-BRCA** supplies the external methylation reference for BC comparisons,
XAI and CpG prioritisation. The UCSC Xena 450K matrix includes
785 primary tumors and 98 normal samples used here. Five metastases are excluded.
GSE66695 is the discovery cohort. GSE52865 provides an independent classification
test. Use `--include-geo-comparisons` with `--stage accumulate` for additional
GEO sensitivity plots.

## Build the reference

Run from `breast_cancer_analysis/`:

```bash
python external_evaluation/download_datasets.py
python external_evaluation/build_tcga_reference.py
python run_pipeline.py --stage accumulate --folder data_corr_0.33_knn_n_3000_n_neg_10000
```

The Xena matrix is under `external_evaluation/raw/`. The builder writes
sample metadata, group statistics, the CpG–gene comparison, the complete
CpG testing universe and validation reports to `external_evaluation/results/TCGA-BRCA/`.
For five-run PNA prioritisation, the external criterion is absolute external
Δβ ≥ 0.20, nominal Welch P < 0.01, BH FDR < 0.01, and matching nonzero effect
direction in GSE66695. BH uses the full TCGA-BRCA CpG universe.

Figure 8 uses models trained on GSE66695 with 143 prioritised CpGs.
The pipeline applies these models to 17 normal and 40 tumour samples from
GSE52865 without refitting. Predictions and confusion matrices are under the
dataset’s `generated/independent_classification_GSE52865/` directory.

## External support plots

The accumulation stage writes the seed, NIAPU and PNA comparisons to
`generated/consensus_delta_beta/`. The `plots/` directory contains the figures.
The matching `data/` files end in `_cpgs.tsv` and `_counts.tsv`. Use the
`intersection_ge_0.20` files for S21, `intersection_ge_0.10` for S22 and
`intersection_ge_0.30` for S27.
