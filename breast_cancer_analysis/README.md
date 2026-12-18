# Breast cancer analysis

Start with the [repository run guide](../README.md) for setup, training and
figure generation. The [Zenodo checklist](../Zenodo_reproducibility.md) lists
the prepared inputs and where to put them.

## Prepare the original cohort from GEO

Skip this step if you have restored the prepared `raw/` files. Supply the original `raw/seed_probes.csv` and the two probe exclusion lists first. The preparation script uses the seed file to rebuild the MeinteR seed list.

Run from the repository root:

```bash
(
  cd breast_cancer_analysis
  python external_evaluation/download_datasets.py
  python preprocess_raw_data/prepare_gse66695.py --output-dir raw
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
| `independent_external_cohort/plots/` | GSE52865 cross-validation figure |
| `xai/` and `umap/` | Node explanations and embedding plots |

See [external evaluation](external_evaluation/README.md) for cohort details.
