# DNA methylation biomarker analysis

This repository trains models to prioritise CpG sites for breast cancer and acute
myeloid leukaemia (AML), and provides the publication figures and their source tables.

The analyses cover [breast cancer](breast_cancer_analysis/README.md) and [AML](aml_analysis/README.md).

## Publication figures and source data

The [publication folder](publicaton_figures/) contains the final PDFs and
[Publication_Figure_Data.xlsx](publicaton_figures/Publication_Figure_Data.xlsx).
The workbook follows Figures 2–9 and S1–S27 in order. Each worksheet includes
source tables, plotting notes and a preview. Figure 1 is excluded.

- **S25** shows external support for AML at |Δβ| ≥ 0.30.
- **S26** shows external support for breast cancer at |Δβ| ≥ 0.30.
- **S27** shows the full methylation distributions for all 143 prioritised breast cancer CpGs across five pages.

## Preprocessing benchmark

Figures 2 and S1 compare ten preprocessing configurations. The workbook
records the selected validation and test scores and their source files.
