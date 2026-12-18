# AML external evaluation

The methylation reference compares GSE40279 controls and GSE62298 AML samples. The independent
cross-validation figure uses GSE63409.

## Build the reference

If the reference is missing, run these commands from `aml_analysis/`:

```bash
python external_evaluation/download_datasets.py
python external_evaluation/evaluate_datasets.py
python external_evaluation/validate_results.py
```

The reference tables and validation report are in `external_evaluation/results/`.
Generate figures with [the repository run guide](../../README.md#3-generate-figures).
For cohort definitions, statistics and advanced comparisons, see [Methods](METHODS.md).
