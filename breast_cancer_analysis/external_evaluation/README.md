# Breast cancer external evaluation

**TCGA-BRCA** supplies the external methylation reference for BC comparisons,
XAI, classification and CpG prioritisation. The UCSC Xena 450K matrix includes
785 primary tumors and 98 normal samples used here. Five metastases are excluded.
GSE66695 is the discovery cohort. GSE52865 provides an independent classification
test. Use `--include-geo-comparisons` with `--stage accumulate` for additional
GEO sensitivity plots.

## Build the reference

Run from `breast_cancer_analysis/`:

```bash
python external_evaluation/download_datasets.py
python external_evaluation/build_tcga_reference.py
python run_pipeline.py --stage accumulate --folder data_corr_0.2_knn_n_3000_n_neg_10000
```

The Xena matrix is under `external_evaluation/raw/`. The builder writes
sample metadata, group statistics, the CpG–gene comparison, the complete
CpG testing universe and validation reports to `external_evaluation/results/TCGA-BRCA/`.
For five-run PNA prioritisation, the external criterion is absolute external
Δβ ≥ 0.20, nominal Welch P < 0.01, BH FDR < 0.01, and matching nonzero effect
direction in GSE66695. BH uses the full TCGA-BRCA CpG universe.

The original GSE101961/GSE226569 reference remains in `results/`. The legacy
download option, reference scripts and [historical methods](METHODS.md)
document that comparison. Use the original release artifacts for exact
manuscript reproduction.

## NIAPU and PNA at matched measurable ranks

From the breast cancer analysis directory, run

```bash
python external_evaluation/plot_measurable_top_k.py --folder data_corr_0.33_knn_n_3000_n_neg_10000
```

The script verifies the saved discovery rankings against the NIAPU test nodes
and all five PNA runs, and checks effects and significance against TCGA-BRCA.
It preserves discovery order, removes sites missing from either external group,
and compares the methods through the shorter measured list. The plot is under
`generated/consensus_delta_beta/plots/` with all counts and sites under `data/`.
