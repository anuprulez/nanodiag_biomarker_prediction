"""Build the full EPIC universe before restricting to annotated 450K discovery probes."""

from gse124413 import BASE, RESULTS, SERIES, MATRIX, METADATA, metadata, cohort
import json
import pandas as pd


def main():
    raw = BASE / "raw"
    RESULTS.mkdir(exist_ok=True)
    meta = metadata(raw / METADATA)
    meta.to_csv(RESULTS / "GSE124413_samples.tsv", sep="\t")
    tmp = RESULTS / "GSE124413_beta.bin.part"
    with tmp.open("wb") as f:
        _, t = cohort(raw / MATRIX, meta, set(), full=True, store=f)
    ann = pd.read_table(BASE.parent / "raw/GPL13534_probe_annotation.tsv", dtype=str, index_col="ID")
    t["Genes"] = (
        t.CpG_ID.map(ann.UCSC_RefGene_Name)
        .fillna("")
        .map(lambda x: ";".join(dict.fromkeys(x.split(";"))))
    )
    t["annotation_status"] = t.Genes.ne("").map({True: "gene_associated", False: "unannotated"})
    t.to_csv(RESULTS / "shared_cpg_statistics.tsv", sep="\t", index=False)
    g = t.loc[t.Genes.ne(""), t.columns[:8]].copy()
    g["Gene"] = t.loc[g.index, "Genes"].str.split(";")
    g = g.explode("Gene")
    g["CpG_Gene"] = g.CpG_ID + "_" + g.Gene
    g["CHR"] = g.CpG_ID.map(ann.CHR)
    g["MAPINFO_hg19"] = g.CpG_ID.map(ann.MAPINFO)
    g.to_csv(RESULTS / "cpg_gene_beta_comparison.tsv", sep="\t", index=False)
    tmp.replace(RESULTS / "GSE124413_beta.bin")
    info = dict(
        datasets={SERIES: dict(samples=len(meta), AML=459, healthy=41, platform="GPL23976")},
        shared_cpgs=len(t),
        cpg_gene_rows=len(g),
        annotation="GPL13534 gene mappings for matching discovery CpGs",
        delta="AML minus normal marrow",
        missing_policy="Omit missing observations per site",
    )
    (RESULTS / "analysis_report.json").write_text(json.dumps(info, indent=2))
    (RESULTS / "summary.md").write_text(
        f"# GSE124413 childhood AML\n\n459 pretreatment AML samples and 41 normal marrow samples. BH correction across {len(t):,} EPIC cg probes.\n"
    )


if __name__ == "__main__":
    main()
