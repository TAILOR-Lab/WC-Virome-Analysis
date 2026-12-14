"""
Fig_01_C_prep.py
===============
Prepare the taxonomy/abundance table that feeds the metacoder heat tree (Panel C).

Runs in Python so the Texas-only filtering stays identical to the other panels,
then hands a tidy table to the R script (Fig_01_C_species_tree.R).

For every viral species observed in the Texas samples we emit:
    - the full lineage ranks (prefixes like 'k__' stripped),
    - a single 'lineage' string  Viruses;<phylum>;...;<species>,
    - total_reads    : summed read_count across all TX samples,
    - total_RPKMF    : summed RPKMF across all TX samples,
    - n_samples      : how many distinct samples the species appears in (prevalence).

Output:
    output/Fig_01_C_taxonomy_abundance.tsv
"""

import pandas as pd

from fig01_common import load_full_table, OUTPUT_DIR, WC_START, WC_END

RANKS = ["kingdom", "phylum", "tclass", "order", "family", "genus", "species"]
RANK_OUT = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]


def strip_prefix(s: pd.Series) -> pd.Series:
    """Remove the 'x__' rank prefix EsViritu uses (k__Viruses -> Viruses)."""
    return s.astype(str).str.replace(r"^[a-z]__", "", regex=True).str.strip()


def build_node_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-node stats for every taxon at every rank, keyed by its full lineage path
    (e.g. 'Viruses;Pisuviricota;...;Coronaviridae'). Computed from the raw
    per-sample detections so counts are correct at every level:
        n_samples = # UNIQUE samples in which ANY descendant was detected (prevalence)
        n_species = # distinct species under the node (richness)
        wc_RPKMF  = summed RPKMF over descendants detected DURING the World Cup
                    window only (WC_START..WC_END); 0 if never seen during the WC.
    n_samples is a true unique count, NOT the sum of child prevalences, so a family
    is never credited with more samples than actually contained it.
    """
    # Per-row RPKMF that counts only when the sample was collected during the WC
    # window; outside-window (or undated) rows contribute 0. Summing this column
    # then gives each node its World-Cup-only abundance.
    in_wc = df["Date"].between(WC_START, WC_END)
    df = df.assign(wc_RPKMF_row=df["RPKMF"].where(in_wc, 0.0))

    rows = []
    for i in range(len(RANKS)):
        cols = RANKS[: i + 1]
        grp = (
            df.groupby(cols)
            .agg(n_samples=("sample_ID", "nunique"),
                 n_species=("species", "nunique"),
                 wc_RPKMF=("wc_RPKMF_row", "sum"))
            .reset_index()
        )
        grp["path"] = grp[cols].apply(lambda r: ";".join(r.values), axis=1)
        grp["rank"] = RANK_OUT[i]
        rows.append(grp[["path", "rank", "n_samples", "n_species", "wc_RPKMF"]])
    return pd.concat(rows, ignore_index=True)


def main():
    df = load_full_table()

    # Keep only rows with a real read_count and a species label.
    df = df[df["species"].notna()].copy()
    for r in RANKS:
        df[r] = strip_prefix(df[r])

    # Drop unclassified / empty species so the tree tips are meaningful.
    df = df[~df["species"].isin(["", "nan"])]

    # Per-species aggregation across all TX samples.
    agg = (
        df.groupby(RANKS, as_index=False)
        .agg(total_reads=("read_count", "sum"),
             total_RPKMF=("RPKMF", "sum"),
             n_samples=("sample_ID", "nunique"))
    )
    agg = agg.rename(columns=dict(zip(RANKS, RANK_OUT)))
    print(agg)
    # One lineage string for metacoder's parse_tax_data.
    agg["lineage"] = agg[RANK_OUT].apply(lambda row: ";".join(row.values), axis=1)

    out = OUTPUT_DIR / "Fig_01_C_taxonomy_abundance.tsv"
    agg.to_csv(out, sep="\t", index=False)
    print(f"species rows: {len(agg)}   phyla: {agg['phylum'].nunique()}   "
          f"families: {agg['family'].nunique()}   genera: {agg['genus'].nunique()}")
    print(f"  saved -> {out}")

    # Per-node stats (prevalence + richness) that drive the heat tree's color/size.
    node_tbl = build_node_table(df)
    node_out = OUTPUT_DIR / "Fig_01_C_node_stats.tsv"
    node_tbl.to_csv(node_out, sep="\t", index=False)
    print(f"nodes: {len(node_tbl)}   (max n_samples = {node_tbl['n_samples'].max()})")
    print(f"  saved -> {node_out}")


if __name__ == "__main__":
    main()
