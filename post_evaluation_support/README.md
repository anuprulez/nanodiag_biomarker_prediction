# Shared post-evaluation tools

The disease pipelines call these tools during `--stage accumulate` to generate
methylation, expression, and independent-cohort results. Follow the
[repository run guide](../README.md#3-generate-figures) to run them and the
[environment setup](../README.md#1-set-up-the-environment) for R and Python dependencies.

Find results under each dataset’s `generated/` directory. The
[breast cancer](../breast_cancer_analysis/external_evaluation/README.md)
and [AML](../aml_analysis/external_evaluation/README.md) guides describe
the current cohorts. [Methods](METHODS.md) also covers historical workflows.

Use the [publication workbook](../publicaton_figures/Publication_Figure_Data.xlsx)
for Figures 2–9 and S1–S28. The standalone `publish_figures.py` exporter
targets an earlier figure list ending at S23.
