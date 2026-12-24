"""Recompute GSE124413 comparisons from discovery predictions only."""
from aml_validation_plots import EPIC_THRESHOLD

import numpy as np
import pandas as pd
from epic_reference import reference
from replication_metrics import INTERNAL, EXTERNAL, annotate_candidates
from accumulate_evaluation import threshold_delta_beta_composite, top20_correlation_plot
import matplotlib.pyplot as plt


def output(fig, out, name):
    for fmt in ["pdf", "png", "svg"]:
        fig.savefig(out / "plots" / f"{name}.{fmt}", dpi=115, facecolor="white")
    plt.close(fig)


def compare(base, *, donor_reference=None):
    out = base / "model_comparisons"
    for folder in ["data", "plots"]:
        (out / folder).mkdir(exist_ok=True, parents=True)
    generated = base if base.name == "generated" else base.parent
    inputs = base / "consensus_delta_beta/data" if base.name == "generated" else base
    if donor_reference is None:
        accession = "GSE124413"
        stats = reference(base).set_index("CpG_ID")
        prior = pd.read_table(inputs / "ranked_epic_statistics.tsv", index_col=0)
    else:
        accession = "GSE63409"
        stats = donor_reference.set_index("CpG_ID")
        prior = pd.read_table(base / "ranked_donor_statistics.tsv", index_col=0)
    if base.name not in ("generated", accession) or f"AML_{accession}_n" not in stats:
        raise ValueError("Reference cohort does not match report directory")
    np.testing.assert_allclose(stats.loc[prior.index, EXTERNAL], prior[EXTERNAL], atol=1e-10)
    np.testing.assert_allclose(stats.loc[prior.index, "External_FDR"], prior.External_FDR, atol=1e-10)
    suffix = generated.parent.name.removeprefix("data_")
    root = generated / "evaluation"
    models = sorted(
        p.name.split("_all_predictions_")[1].split("_corr_")[0]
        for p in (root / "run1").glob("likely_positive_all_predictions_*.tsv")
    )
    rows = []
    for model in sorted(models, key=lambda m: m != "PNA"):
        groups = {}
        for group in ["likely_positive", "negative"]:
            calls = []
            for run in range(1, 6):
                path = root / f"run{run}" / f"{group}_all_predictions_{model}_{suffix}.tsv"
                x = pd.read_table(path, usecols=["CpG_ID", INTERNAL, "prediction_group", "pred_labels"])
                if not x.prediction_group.eq(group).all():
                    raise ValueError(path)
                x = x.groupby("CpG_ID")[INTERNAL].mean().rename(f"run{run}")
                calls.append(x)
            joined = pd.concat(calls, axis=1)
            joined["n_runs"] = joined.count(axis=1)
            joined[INTERNAL] = joined.iloc[:, :5].mean(axis=1)
            joined = joined.join(stats).reset_index()
            t = annotate_candidates(joined, EPIC_THRESHOLD, fdr_threshold=0.01, p_value_threshold=0.01)
            t["measured"] = t[EXTERNAL].notna() & t[INTERNAL].notna()
            t.to_csv(out / "data" / f"{model}_{group}.tsv", sep="\t", index=False)
            for run in range(6):
                mask = t.n_runs.eq(5) if not run else t[f"run{run}"].notna()
                z = t[mask & t.measured].copy()
                if run:
                    z[INTERNAL] = z[f"run{run}"]
                for cut in [0.1, 0.2, 0.3]:
                    hits = annotate_candidates(
                        z, cut, fdr_threshold=0.01, p_value_threshold=0.01
                    ).Meets_exploratory_criterion.sum()
                    rows.append(
                        dict(
                            model=model,
                            group=group,
                            run=run or "intersection",
                            threshold=cut,
                            total=mask.sum(),
                            measured=len(z),
                            passed=hits,
                            percent=100 * hits / len(z) if len(z) else np.nan,
                        )
                    )
            groups[group] = t[t.n_runs.eq(5) & t.measured].copy()
            if model == "PNA" and group == "likely_positive":
                passed = set(groups[group].loc[groups[group].Meets_exploratory_criterion, "CpG_ID"])
                assert passed == set(pd.read_table(inputs / "screen.tsv").CpG_ID)
        print(model, [len(v) for v in groups.values()], flush=True)
        if all(len(v) for v in groups.values()):
            for cut in [0.1, 0.2, 0.3]:
                fig, _ = threshold_delta_beta_composite(groups, f"{model} · {accession}", 5, cut)
                output(fig, out, f"{model}_delta_beta_{cut:.2f}")
        for label, key in [("internal", INTERNAL), ("external", EXTERNAL)]:
            z = (
                groups["likely_positive"]
                .sort_values(key, key=lambda x: x.abs(), ascending=False)
                .head(20)
            )
            if z.empty:
                continue
            z.to_csv(out / "data" / f"{model}_top20_{label}.tsv", index=False, sep="\t")
            fig = top20_correlation_plot(
                z.rename(columns={INTERNAL: "Internal_delta_beta", EXTERNAL: "External_delta_beta"}),
                model,
                label,
            )
            fig.axes[0].set_ylabel(f"{accession} Δβ")
            output(fig, out, f"{model}_top20_{label}")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "data/model_summary.tsv", sep="\t", index=False)
    return summary
