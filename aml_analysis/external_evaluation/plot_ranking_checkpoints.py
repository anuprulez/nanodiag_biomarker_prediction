"""Plot equal-depth GSE124413 support using the saved five-run rankings."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from plot_measurable_top_k import METHODS

GROUP = Path(__file__).resolve().parents[1] / "data_corr_0.33_knn_n_3000_n_neg_10000/generated/GSE124413/consensus_delta_beta"
STEM = "NIAPU_vs_PNA_ranking_checkpoints_GSE124413"
K = np.array([20, 50, 100, 150, 200, 252])


def render(group):
    data = group / "data"
    ranked = pd.read_table(data / "aml_seeds_niapu_pna_top_k_GSE124413.tsv")
    reference = pd.read_table(data / "NIAPU_vs_PNA_top_k_measurable_GSE124413.tsv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.5), sharey=True)
    fig.subplots_adjust(left=.10, right=.97, top=.73, bottom=.16, wspace=.16)
    tables = []
    for ax, cutoff in zip(axes, [.1, .2, .3]):
        counts = pd.DataFrame({"absolute_delta_beta_threshold": cutoff, "k": K})
        y = np.arange(len(K))
        for i, (label, (method, color)) in enumerate(METHODS.items()):
            rows = ranked.loc[ranked.group.eq(label) & ranked.measured].sort_values("k")
            if not rows.CpG_ID.is_unique or len(rows) < K[-1]:
                raise ValueError(f"Invalid ranking for {method}")
            delta = rows.Delta_beta_AML_minus_healthy
            passed = (delta.abs().ge(cutoff) & rows.External_p_value.lt(.01)
                      & rows.External_FDR.lt(.01)
                      & (delta * rows.Internal_delta_beta_AML_minus_healthy).gt(0))
            values = passed.cumsum().to_numpy()[K - 1]
            saved = reference[reference.absolute_delta_beta_threshold.eq(cutoff)]
            np.testing.assert_array_equal(values, saved.set_index("k").loc[K, method])
            counts[method] = values
            bars = ax.barh(y + (i - .5)*.36, values, height=.30, color=color)
            ax.bar_label(bars, padding=4, color=color, fontsize=12)
        tables.append(counts)
        ax.set_title(f"External |Δβ| ≥ {cutoff:.2f}", fontsize=15, pad=12)
        ax.set_yticks(y, [f"Top {k}" for k in K])
        ax.set_ylim(len(y)-.5, -.5)
        ax.set_xlim(0, counts[["NIAPU","PNA"]].max().max()*1.23)
        ax.set_xticks([])
        ax.tick_params(length=0, labelsize=13, pad=10)
        ax.spines[:].set_visible(False)
        for line in y[:-1]+.5:
            ax.axhline(line, color="#dae1e7", lw=.8)
    fig.suptitle("AML ranking efficiency · CpGs meeting the GSE124413 criterion", fontsize=18, y=.975)
    fig.legend(handles=[Patch(color=c, label=m) for m,c in METHODS.values()],
               loc="upper center", bbox_to_anchor=(.5,.92), ncol=2, frameon=False, fontsize=13)
    fig.text(.5,.091,"Top K measurable CpGs per method  ·  Bar lengths use separate scales for each threshold",
             ha="center", fontsize=12)
    fig.text(.5,.042,"External P < 0.01 and FDR < 0.01 with concordant nonzero Δβ in GSE58477 and GSE124413",
             ha="center", fontsize=11, color="#434d58")
    pd.concat(tables).to_csv(data / f"{STEM}.tsv", sep="\t", index=False)
    for ext in ("pdf","svg","png"):
        fig.savefig(group / "plots" / f"{STEM}.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context({"pdf.fonttype":42, "svg.fonttype":"none", "font.family":"DejaVu Sans"}):
        render(GROUP)
