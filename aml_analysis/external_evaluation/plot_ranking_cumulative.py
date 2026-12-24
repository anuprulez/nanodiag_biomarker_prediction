"""GSE124413 cumulative support with the six equal-depth checkpoints."""
from plot_ranking_checkpoints import GROUP, METHODS, K, STEM, plt, np, pd
from matplotlib.ticker import MaxNLocator


def render(group):
    data = group / "data"
    ranked = pd.read_table(data / "aml_seeds_niapu_pna_top_k_GSE124413.tsv")
    reference = pd.read_table(data / "NIAPU_vs_PNA_top_k_measurable_GSE124413.tsv")
    checks = pd.read_table(data / f"{STEM}.tsv")
    fig, axes = plt.subplots(1, 3, figsize=(15,5.6))
    fig.subplots_adjust(left=.06,right=.98,top=.72,bottom=.22,wspace=.20)
    k = np.arange(1,K[-1]+1)
    for ax, cutoff in zip(axes,[.1,.2,.3]):
        for (label,(name,color)), marker in zip(METHODS.items(),["o","D"]):
            rows = ranked.loc[ranked.group.eq(label) & ranked.measured].sort_values("k").head(len(k))
            delta = rows.Delta_beta_AML_minus_healthy
            hits = (delta.abs().ge(cutoff) & rows.External_p_value.lt(.01)
                    & rows.External_FDR.lt(.01) & (delta*rows.Internal_delta_beta_AML_minus_healthy).gt(0))
            y = np.r_[0,hits.cumsum().to_numpy()]
            for table, ranks in [(reference,k),(checks,K)]:
                saved = table[table.absolute_delta_beta_threshold.eq(cutoff)].set_index("k")
                np.testing.assert_array_equal(y[ranks],saved.loc[ranks,name])
            ax.step(np.r_[0,k],y,where="post",color=color,lw=2,label=name,marker=marker,
                    markevery=K.tolist(),ms=8 if marker=="o" else 6,mec="white",mew=.7)
        ax.set_title(f"External |Δβ| ≥ {cutoff:.2f}",fontsize=15,pad=11)
        ax.set_xticks(np.r_[0,K])
        ax.set_xlim(-3,260)
        ax.set_ylim(-.04*ax.get_ylim()[1],ax.get_ylim()[1]*1.05)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
        ax.grid(color="#e0e5ea",lw=.7)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=11,length=0,pad=6)
    axes[0].set_ylabel("Cumulative supported CpGs",fontsize=13)
    fig.suptitle("AML ranking efficiency · External methylation support in GSE124413",fontsize=18,y=.974)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.91),
               ncol=2,frameon=False,fontsize=13)
    fig.text(.52,.105,"Top K measurable CpGs per method",ha="center",fontsize=13)
    fig.text(.52,.038,"External P < 0.01 and FDR < 0.01 with concordant nonzero Δβ in GSE58477 and GSE124413",
             ha="center",fontsize=11,color="#434d58")
    for ext in ("pdf","svg","png"):
        fig.savefig(group/"plots"/f"NIAPU_vs_PNA_cumulative_GSE124413.{ext}",dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context({"pdf.fonttype":42,"svg.fonttype":"none","font.family":"DejaVu Sans"}):
        render(GROUP)
