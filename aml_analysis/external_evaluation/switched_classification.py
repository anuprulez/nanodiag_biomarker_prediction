"""Audit three cohorts, then evaluate the frozen donor-screened panel on GSE124413."""

import gzip
import json
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from post_evaluation_support import classifiers, foundations, analysis, publication
import gse124413 as epic
import gse63409 as donors
import aml_validation_plots as plots
import matplotlib.pyplot as plt


def audit(config, panel, group):
    # Compare raw cell fractions, not donor means, on a separate random probe sample.
    with gzip.open(donors.SOURCE, "rt") as stream:
        for line in stream:
            if line.startswith("!series_matrix_table_begin"):
                break
        raw = pd.read_table(stream, index_col=0, na_values=["null", "NULL"]).iloc[:-1].T
    ids = pd.read_table(donors.RESULTS / "specimens.tsv", index_col=0)
    if not raw.index.equals(ids.index):
        raise ValueError("Specimen identifiers disagree")
    universe = pd.read_table(
        epic.RESULTS / "shared_cpg_statistics.tsv", usecols=["CpG_ID"]
    ).CpG_ID
    with gzip.open(config.p_arrays, "rt") as stream:
        next(stream)
        discovery = {line.split("_", 1)[0].split("\t")[0] for line in stream}
    common = sorted(set(raw.columns) & set(universe) & discovery - set(panel))
    probes = list(np.random.default_rng(42).choice(common, 8192, replace=False))
    original = analysis.read_original(config.p_arrays, set(probes))
    x, meta = epic.read_beta(epic.BASE / "raw", set(panel + probes))
    if not x.index.equals(
        pd.read_table(epic.RESULTS / "GSE124413_samples.tsv", index_col=0).index
    ):
        raise ValueError("EPIC subject order mismatch")
    frames = {"GSE58477": original, "GSE63409": raw, "GSE124413": x}
    checks = []
    for a, b in combinations(frames, 2):
        df = pd.concat([frames[a][probes], frames[b][probes]], verify_integrity=True)
        n = len(frames[a])
        corr = df.T.corr(min_periods=512).iloc[:n, n:]
        print(a, b, df.notna().sum(1).describe(), flush=True)
        if corr.isna().any().any():
            raise ValueError("Insufficient fingerprint measurements")
        top = corr.stack().idxmax()
        flagged = []
        for i, j in corr.stack().loc[lambda r: r >= 0.99].index:
            pair = df.loc[[i, j]].T.dropna()
            delta = (pair[i] - pair[j]).abs()
            residual = pair.subtract(df.median(axis=0).loc[pair.index], axis=0)
            flagged.append(
                dict(
                    samples=[i, j],
                    shared=len(pair),
                    r=float(corr.loc[i, j]),
                    mean_absolute_difference=float(delta.mean()),
                    exact_matches=int(delta.eq(0).sum()),
                    residual_r=float(residual[i].corr(residual[j])),
                )
            )
        checks.append(
            dict(
                pair=[a, b],
                flagged=flagged,
                overlapping_accessions=0,
                samples=[len(frames[a]), len(frames[b])],
                closest=list(top),
                max_correlation=float(corr.loc[top]),
                pairs_ge_0_99=int((corr >= 0.99).sum().sum()),
            )
        )
    (group / "data/overlap.json").write_text(
        json.dumps(dict(probes=probes, checks=checks), indent=2)
    )
    print(checks, flush=True)
    if any(c["pairs_ge_0_99"] for c in checks if "GSE124413" in c["pair"]) or any(
        f["mean_absolute_difference"] < 0.01 or f["residual_r"] > 0.90
        for c in checks
        for f in c["flagged"]
    ):
        raise ValueError("Review highly correlated samples before fitting")
    return x.reindex(columns=panel), meta


def classify(config, runs, output):
    group = output / "independent_classification_gse124413"
    for name in ["plots", "data", "cross_validation"]:
        (group / name).mkdir(exist_ok=True, parents=True)
    screen = pd.read_table(output / "GSE63409/screen.tsv")
    panel = sorted(screen.CpG_ID)
    manifest = pd.read_csv(config.p_split_manifest)
    seeds = set(
        manifest.loc[manifest.source.eq("seed"), "feature_name"].str.split("_").str[0]
    )
    if (
        not panel
        or seeds.intersection(panel)
        or not screen.n_runs.eq(5).all()
        or "AML_GSE63409_n" not in screen
    ):
        raise ValueError("Invalid discovery panel")
    plan = dict(
        training="GSE124413",
        prioritisation="GSE63409",
        features=panel,
        folds=5,
        seed=20261031,
        threshold=0.5,
    )
    (group / "frozen_analysis_plan.json").write_text(json.dumps(plan, indent=2))
    x, meta = audit(config, panel, group)
    measured = x.notna().any()
    pd.DataFrame(
        {"CpG_ID": panel, "measured": measured.values, "missing": x.isna().sum().values}
    ).to_csv(group / "data/probe_coverage.tsv", sep="\t", index=False)
    panel = measured.index[measured].tolist()
    if not panel:
        raise ValueError("No prioritised probes available")
    x = x[panel]
    meta = meta.copy()
    meta["donor"] = meta.subject
    x.to_csv(group / "data/independent_beta.tsv.gz", sep="\t")
    print(x.isna().sum(), flush=True)
    torch.set_num_threads(4)
    settings = foundations.original_settings(plots.ROOT, config)
    models = {
        "Random Forest": RandomForestClassifier,
        "XGBoost": XGBClassifier,
        "TabPFN3": None,
        "TabICLv2": None,
    }
    assignments = StratifiedKFold(5, shuffle=True, random_state=plan["seed"])
    results = []
    for fold, (train, test) in enumerate(assignments.split(x, meta.label), 1):
        if set(meta.donor.iloc[train]) & set(meta.donor.iloc[test]):
            raise ValueError("Subject leakage")
        meta.loc[meta.index[test], "fold"] = fold
        for name, estimator in models.items():
            print(fold, name, flush=True)
            model = (
                estimator(**classifiers.PARAMETERS[name])
                if estimator
                else foundations.foundation_estimator(name, settings[name])
            )
            pipeline = (
                make_pipeline(SimpleImputer(strategy="median"), model)
                if estimator
                else model
            )
            pipeline.fit(x.iloc[train], meta.label.iloc[train].to_numpy())
            prob = pipeline.predict_proba(x.iloc[test])[:, 1]
            rows = meta.iloc[test].copy()
            rows["probability"] = prob
            rows["model"] = name
            rows["predicted_label_at_0_5"] = (prob >= 0.5).astype(int)
            rows["cohort"] = "GSE124413_subject_CV"
            rows.to_csv(group / "cross_validation" / f"{name}_fold{fold}.tsv", sep="\t")
            results.append(rows.reset_index())
    meta.to_csv(group / "cross_validation/fold_assignments.tsv", sep="\t")
    cv = pd.concat(results, ignore_index=True)
    cv.to_csv(
        group / "cross_validation/out_of_fold_predictions.tsv", sep="\t", index=False
    )
    render(group, cv, panel)


def render(group, cv, panel):
    metrics = []
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.7), layout="constrained")
    for ax, (name, rows) in zip(axes, cv.groupby("model", sort=False), strict=True):
        if (
            len(rows) != 500
            or not rows.sample_id.is_unique
            or set(rows.series) != {"GSE124413"}
        ):
            raise ValueError("Invalid held-out predictions")
        y, p = rows.label, rows.predicted_label_at_0_5
        cm = confusion_matrix(y, p)
        rates = cm / cm.sum(1, keepdims=True)
        metrics.append(
            dict(
                model=name,
                accuracy=accuracy_score(y, p),
                macro_F1=f1_score(y, p, average="macro"),
                AUROC=roc_auc_score(y, rows.probability),
                AP=average_precision_score(y, rows.probability),
                TN=cm[0, 0],
                FP=cm[0, 1],
                FN=cm[1, 0],
                TP=cm[1, 1],
            )
        )
        ax.imshow(rates, cmap="Purples", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                f"{v}\n{rates[i,j]:.1%}",
                ha="center",
                va="center",
                color="white" if rates[i, j] > 0.55 else "black",
                fontsize=14,
            )
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Normal", "AML"],
            yticklabels=["Normal", "AML"],
            title=name,
            xlabel="Predicted",
        )
        ax.grid(False)
    axes[0].set_ylabel("Observed")
    fig.suptitle(
        f"GSE124413 · Five-fold subject-level cross-validation · {len(panel)} CpGs",
        fontsize=17,
    )
    pd.DataFrame(metrics).to_csv(
        group / "data/classification_metrics.tsv", sep="\t", index=False
    )
    publication.save_publication(fig, group, "GSE124413_CV_confusion_matrices")
    fig = plots.discrimination(
        cv,
        "GSE124413",
        len(panel),
        "Five-fold subject-level CV · 459 AML and 41 normal marrow samples",
    )
    publication.save_publication(fig, group, "GSE124413_CV_ROC_PR")
