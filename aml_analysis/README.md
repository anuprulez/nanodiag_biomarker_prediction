# AML analysis

Start with the [repository run guide](../README.md) for setup, training and
figure generation. The [Zenodo checklist](../Zenodo_reproducibility.md) lists
the prepared inputs and where to put them.

## Prepare the original cohort from GEO

Skip this step if you have restored the prepared `raw/` files. Supply the GPL13534 platform snapshot or SOFT file and the two probe exclusion lists first.

Run from the repository root:

```bash
(
  cd aml_analysis
  python preprocess_raw_data/download_geo_datasets.py
  python preprocess_raw_data/harmonise_geo_datasets.py
  python preprocess_raw_data/annotate_combined_beta.py --apply
  python preprocess_raw_data/select_aml_differential_cpgs.py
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
| `independent_external_cohort/plots/` | GSE63409 cross-validation figure |
| `xai/` and `umap/` | Node explanations and embedding plots |

See [external evaluation](external_evaluation/README.md) for cohort details.
