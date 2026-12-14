import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import mannwhitneyu

project_dir = Path(__file__).resolve().parents[2]
output_dir = project_dir / "scripts" / "Fig_02" / "output" / "D"
output_dir.mkdir(parents=True, exist_ok=True)

tax_level="species_subspecies"

# Atlanta is missing...
host_cities = [
    "Dallas, TX",
    "Houston, TX",
    "Carson, CA",
    "Newark, NJ",
    "Providence, RI",
    "Winthrop, MA",
    "San Francisco, CA",
    "Arlington, TX",
    "DFW Airport, TX",
]

LINE_COLORS = {"host": "#D85A30", "non-host": "#378ADD"}  # coral / blue

STATUS_COLORS = {
    "baseline":  "#1D9E75",  # teal
    "perturbed": "#D85A30",  # coral
    "control":   "#378ADD",  # blue
    "recovery":  "#EF9F27",  # amber
}
STATUS_ORDER = ["baseline", "perturbed", "control", "recovery"]

def categorize_as_sample_status(df, host_cities=None, start_date="2026-06-11", end_date="2026-07-19"):
    """
    Label 'sample_status' as baseline, control, or perturbed based on date and city.
    
    baseline:  collected before start_date
    perturbed: collected on/after start_date AND city is in host_cities
    control:   collected on/after start_date AND city is NOT in host_cities
    recovery:  collected after end_date (the WC final) AND city is in host_cities
    """
    if host_cities is None:
        host_cities = globals().get("host_cities", [])
    df = df.copy()
    cutoff = pd.Timestamp(start_date)
    recovery = pd.Timestamp(end_date)
    
    dates = pd.to_datetime(df["Date"])
    is_post_cutoff = dates >= cutoff
    is_post_recovery = dates > recovery
    is_host = df["City"].isin(host_cities)
 
    conditions = [
        ~is_post_cutoff,
        is_post_recovery & is_host,
        is_post_cutoff & is_host,
        is_post_cutoff & ~is_host,
    ]
    labels = ["baseline", "recovery", "perturbed", "control"]
 
    df["sample_status"] = np.select(conditions, labels, default="unknown")
    return df

def categorize_as_host_vs_nonhost(df):
    """
    Label 'host_status' as host or non-host based on city.
    
    host: city IS in host_cities
    non-host: city is NOT in host_cities
    """
    df = df.copy()
    is_host = df["City"].isin(host_cities)
    df["host_status"] = np.select([is_host, ~is_host], ["host", "non-host"], default="unknown")
    return df

def find_rare_viruses(df, tax_level, threshold=10):
    # pre-window samples only pooled across ALL cities
    # DEBUG: how do I want to define unclassified taxa? (currently included for now). 
    # DEBUG: Some phylum/class/order are unclassified even when subspecies does not contain unclassified.
    
    # keep only baseline samples
    baseline_df = df[df["sample_status"] == "baseline"].copy()
 
    # collapse to distinct sample_ID x tax_level pairs
    distinct_pairs = baseline_df[["sample_ID", tax_level]].drop_duplicates()

    # count distinct sample_IDs per taxon, with full lineage columns
    tax_cols = ["kingdom", "phylum", "tclass", "order", "family", "genus", "species", "subspecies", "species_subspecies"]
    tax_cols = tax_cols[:tax_cols.index(tax_level) + 1]

    distinct_taxa = baseline_df[tax_cols].drop_duplicates()

    taxon_counts = (
        distinct_pairs.groupby(tax_level)["sample_ID"]
        .nunique()
        .reset_index()
        .rename(columns={"sample_ID": "sample_count"})
    )

    taxon_counts = distinct_taxa.merge(taxon_counts, on=tax_level, how="left")

    # keep only taxa seen in `threshold` or fewer samples
    rare_taxa_table = taxon_counts[taxon_counts["sample_count"] <= threshold].copy()
 
    return rare_taxa_table


def score_samples(df, rare_set, novel_set=None):
    """
    Score each sample based on rare and/or novel viruses.
    """
    pairs = df[["sample_ID", tax_level]].drop_duplicates().copy()
    pairs["is_rare"] = pairs[tax_level].isin(rare_set)

    scores = (
        pairs.groupby("sample_ID")["is_rare"]
        .sum()
        .reset_index(name="rare_count")
    )

    if novel_set is not None:
        pairs["is_novel"] = pairs[tax_level].isin(novel_set)
        novel_scores = (
            pairs.groupby("sample_ID")["is_novel"]
            .sum()
            .reset_index(name="novel_count")
        )
        scores = scores.merge(novel_scores, on="sample_ID", how="outer")

    metadata_cols = [
        "sample_ID", "SiteCode", "Site", "City", "Date", "PoolID",
        "sample_status", "host_status"
    ]

    sample_metadata = df[metadata_cols].drop_duplicates(subset="sample_ID")

    scored = sample_metadata.merge(scores, on="sample_ID", how="left")
    scored["rare_count"] = scored["rare_count"].fillna(0)
    if novel_set is not None:
        scored["novel_count"] = scored["novel_count"].fillna(0)
        scored["unusual_count"] = scored["rare_count"] + scored["novel_count"]
    return scored

def plot_timeseries(weekly_line, scored_df=None, start_date="2026-06-11", end_date="2026-07-19",
                    value_col="rare_count", output_path=None):
    fig, ax = plt.subplots(figsize=(10, 5))

    # tournament window — drawn first, sits behind the lines
    ax.axvspan(pd.Timestamp(start_date), pd.Timestamp(end_date),
               color="#f4eee2", zorder=0, label="FIFA World Cup 2026")

    # the two lines
    for status, sub in weekly_line.groupby("host_status"):
        sub = sub.sort_values("Date")
        if scored_df is not None:
            grp = scored_df[scored_df["host_status"] == status]
            n_cities = grp["City"].nunique()
            n_samples = grp["sample_ID"].nunique()
            label = f"{status} cities ({n_cities} cities, {n_samples} samples)"
        else:
            label = f"{status} cities"
        ax.plot(sub["Date"], sub[value_col], color=LINE_COLORS.get(status, "#888780"),
                marker="o", markersize=4, linewidth=2, label=label)

    ax.set_xlabel("Date (Month/Year)")
    ax.set_ylabel("Mean rare taxa per sample (≤ 10 samples per city or novel)")
    ax.set_title("Rare-taxon load over time: host vs non-host cities")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    fig.autofmt_xdate()
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=600, bbox_inches="tight")
    return fig, ax

def plot_bar(scored_df, value_col="rare_count", output_path=None):
    # mean rare count per sample, grouped by sample_status
    means = scored_df.groupby("sample_status")[value_col].mean()

    # fixed, meaningful order; drops "unknown" and any absent group
    means = means.reindex(STATUS_ORDER).dropna()

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = [STATUS_COLORS[s] for s in means.index]
    ax.bar(means.index, means.values, color=colors, width=0.65)

    ax.set_xlabel("Sample group")
    ax.set_ylabel("Mean rare taxa per sample")
    ax.set_title("Rare-taxon load by group")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=600, bbox_inches="tight")
    return fig, ax

def find_novel_viruses(df, tax_level):
    """
    Taxa observed in post-cutoff samples but absent from baseline samples.
    Returns a table with lineage and post-window sample count.
    """
    baseline_taxa = set(
        df.loc[df["sample_status"] == "baseline", tax_level].dropna().unique()
    )

    post_df = df[df["sample_status"].isin(["perturbed", "control", "recovery"])].copy()
    distinct_pairs = post_df[["sample_ID", tax_level]].drop_duplicates()

    tax_cols = ["kingdom", "phylum", "tclass", "order", "family", "genus", "species", "subspecies", "species_subspecies"]
    tax_cols = tax_cols[:tax_cols.index(tax_level) + 1]

    distinct_taxa = post_df[tax_cols].drop_duplicates()

    taxon_counts = (
        distinct_pairs.groupby(tax_level)["sample_ID"]
        .nunique()
        .reset_index()
        .rename(columns={"sample_ID": "post_sample_count"})
    )

    distinct_taxa = distinct_taxa.merge(taxon_counts, on=tax_level, how="left")
    novel_taxa = distinct_taxa[~distinct_taxa[tax_level].isin(baseline_taxa)].copy()
    return novel_taxa

def filter_by_site_continuity(df, min_baseline_samples=26):
    """Keep only sites with minimum historic baseline samples"""
    df = df.copy()
    
    # Count samples per site in baseline period only
    baseline_sites = df[df["sample_status"] == "baseline"].groupby("SiteCode")["sample_ID"].nunique()
    
    # Keep sites with sufficient baseline samples
    all_sites = pd.Index(df["SiteCode"].unique())
    continuous_sites = baseline_sites[baseline_sites >= min_baseline_samples].index
    filtered_sites = all_sites.difference(continuous_sites)
    
    # Diagnostic output
    print(f"Site continuity filter (min_baseline_samples={min_baseline_samples}):")
    print(f"  Total sites: {len(all_sites)}")
    print(f"  Sites kept: {len(continuous_sites)}")
    print(f"  Sites filtered out: {len(filtered_sites)}")
    
    if len(filtered_sites) > 0:
        # Save complete metadata for filtered sites
        filtered_samples = df[df["SiteCode"].isin(filtered_sites)]
        filtered_samples.to_csv(output_dir / "filtered_sites_metadata.tsv", sep="\t", index=False)
        
        # Also save summary info
        filtered_info = baseline_sites.reindex(filtered_sites, fill_value=0).reset_index()
        filtered_info.columns = ["SiteCode", "baseline_sample_count"]
        filtered_info.to_csv(output_dir / "filtered_sites_summary.tsv", sep="\t", index=False)
        
        print(f"  Filtered sites metadata saved to: filtered_sites_metadata.tsv")
        print(f"  Filtered sites summary saved to: filtered_sites_summary.tsv")
        print(f"  Sites filtered: {', '.join(filtered_sites)}")
    
    return df[df["SiteCode"].isin(continuous_sites)]

def plot_heatmap(scored_df, value_col="unusual_count", freq="MS",
                 start_date="2026-06-11", end_date="2026-07-19", output_path=None):
    """
    Heatmap of unusual_count per SiteCode over time.
    Host sites on top, non-host below, separated by a gap row.
    Grey cells = no sample collected that week.
    freq: 'W-SUN' (weekly), '2W' (bi-weekly), 'MS' (monthly)
    """
    df = scored_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    # Step 1 — build host_status lookup before binning
    site_status = (
        df[["SiteCode", "host_status"]]
        .drop_duplicates(subset="SiteCode")
        .set_index("SiteCode")["host_status"]
    )

    # Step 1b — bin to time periods (SiteCode × Date only, no host_status)
    site_time = (
        df.groupby(["SiteCode", pd.Grouper(key="Date", freq=freq)], as_index=False)
        [value_col]
        .mean()
    )

    # Step 2 — pivot to matrix (SiteCode × time bin)
    pivot = site_time.pivot(index="SiteCode", columns="Date", values=value_col)

    # Step 3 — split into host / non-host blocks, sort by SiteCode within each
    host_sites    = sorted(site_status[site_status == "host"].index.tolist())
    nonhost_sites = sorted(site_status[site_status == "non-host"].index.tolist())

    # Step 4 — stack blocks directly (no gap row); divider line added after imshow
    pivot = pd.concat([pivot.reindex(host_sites), pivot.reindex(nonhost_sites)])
    divider_y = len(host_sites) - 0.5

    # Step 5 — draw heatmap
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#CCCCCC")

    n_rows, n_cols = pivot.shape
    fig_h = max(6, n_rows * 0.28)
    fig_w = max(10, n_cols * 0.45)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(
        pivot.values.astype(float),
        aspect="auto",
        cmap=cmap,
        interpolation="nearest"
    )

    # Step 6 — WC window shading (map dates to column indices)
    col_dates = pd.to_datetime(pivot.columns)
    wc_start = pd.Timestamp(start_date)
    wc_end   = pd.Timestamp(end_date)
    col_indices = np.where((col_dates >= wc_start) & (col_dates <= wc_end))[0]
    if len(col_indices) > 0:
        ax.axvspan(col_indices[0] - 0.5, col_indices[-1] + 0.5,
                   color="#888780", alpha=0.18, label="FIFA World Cup 2026")

    # Step 6a — black divider line between host and non-host blocks
    ax.axhline(divider_y, color="black", linewidth=1.5, zorder=5)

    # Step 6b — Y-axis tick labels, colour-coded
    ytick_labels = []
    ytick_colors = []
    for site in list(pivot.index):
        if site in host_sites:
            ytick_labels.append(site)
            ytick_colors.append(LINE_COLORS["host"])
        else:
            ytick_labels.append(site)
            ytick_colors.append(LINE_COLORS["non-host"])

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(ytick_labels, fontsize=9)
    for tick, color in zip(ax.get_yticklabels(), ytick_colors):
        tick.set_color(color)

    # Step 6c — X-axis: one tick every 4 columns to avoid crowding
    step = max(1, n_cols // 20)
    xtick_pos = list(range(0, n_cols, step))
    xtick_labels = [col_dates[i].strftime("%m/%Y") for i in xtick_pos]
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_labels, rotation=45, ha="right", fontsize=9)

    plt.colorbar(im, ax=ax, label=value_col, shrink=0.6, pad=0.01)
    ax.set_title("Unusual-taxon load per site over time", fontsize=13)
    ax.set_xlabel("Date (Month/Year)", fontsize=11)
    ax.set_ylabel("Site code", fontsize=11)
    fig.tight_layout()

    # Step 6d — block labels placed after tight_layout using figure coords,
    # so they sit just outside (left of) the ylabel
    host_mid_frac    = 1 - (len(host_sites) / 2) / n_rows
    nonhost_mid_frac = 1 - (len(host_sites) + len(nonhost_sites) / 2) / n_rows
    ax_pos   = ax.get_position()
    label_x  = ax_pos.x0 * 0.25   # halfway between figure left and axes left edge
    host_y    = ax_pos.y0 + ax_pos.height * host_mid_frac
    nonhost_y = ax_pos.y0 + ax_pos.height * nonhost_mid_frac
    fig.text(label_x, host_y,    "Host",     va="center", ha="center",
             color=LINE_COLORS["host"],     fontsize=10, fontweight="bold", rotation=90)
    fig.text(label_x, nonhost_y, "Non-host", va="center", ha="center",
             color=LINE_COLORS["non-host"], fontsize=10, fontweight="bold", rotation=90)

    if output_path:
        fig.savefig(output_path, dpi=600, bbox_inches="tight")
    return fig, ax

def add_taxon_key(df):
    """
    Create a composite taxon identifier to avoid duplicated subspecies names
    across different species.
    """
    df = df.copy()
    df["species_subspecies"] = df["species"].astype(str) + "|" + df["subspecies"].astype(str)
    return df

def test_host_vs_control_window(scored_df):
    """
    Spatial control: within the World Cup window, compare unusual-taxa load in
    host cities (sample_status == "perturbed") vs non-host cities
    (sample_status == "control").

    One-sided Mann-Whitney U (alternative="greater"), testing the directional
    hypothesis that in-window host load exceeds in-window non-host load.

    Grouping is on sample_status (NOT host_status, which also includes
    out-of-window samples).
    """
    assert "unusual_count" in scored_df.columns, "scored_df missing unusual_count"
    assert not scored_df["unusual_count"].isna().any(), "unusual_count contains NaN"

    perturbed = scored_df.loc[scored_df["sample_status"] == "perturbed", "unusual_count"]
    control = scored_df.loc[scored_df["sample_status"] == "control", "unusual_count"]

    U, p = mannwhitneyu(perturbed, control, alternative="two-sided")

    result = {
        "test": "host_vs_control_window",
        "comparison": "perturbed > control (one-sided)",
        "n_perturbed": int(perturbed.size),
        "n_control": int(control.size),
        "median_perturbed": float(perturbed.median()),
        "median_control": float(control.median()),
        "U": float(U),
        "p_value": float(p),
    }

    print("\n=== host vs control (spatial, in-window) ===")
    print(f"  perturbed (host, in-window):   n={result['n_perturbed']}, "
          f"median={result['median_perturbed']}")
    print(f"  control   (non-host, in-window): n={result['n_control']}, "
          f"median={result['median_control']}")
    print(f"  Mann-Whitney U (perturbed > control): U={result['U']}, "
          f"p={result['p_value']:.6e}")

    pd.DataFrame([result]).to_csv(
        output_dir / "Fig_02_D_stats_host_vs_control.tsv", sep="\t", index=False
    )
    return result


def test_host_window_vs_historic(scored_df, start="2026-06-11", end="2026-07-19",
                                 value_col="rare_count"):
    """
    Temporal baseline: among host-city samples only, compare per-sample
    `value_col` load in the 2026 World Cup window (start..end) against the same
    calendar span (month/day of start..end) pooled across the prior years
    2022-2025.

    value_col selects the metric ("rare_count", "novel_count", or the combined
    "unusual_count"); toggle it to run the test on a different taxa definition.

    One-sided Mann-Whitney U (alternative="greater"), testing the directional
    hypothesis that 2026-window load exceeds the historic-window baseline.
    """
    assert value_col in scored_df.columns, f"scored_df missing {value_col}"
    assert not scored_df[value_col].isna().any(), f"{value_col} contains NaN"

    host = scored_df[scored_df["host_status"] == "host"].copy()
    host["Date"] = pd.to_datetime(host["Date"])

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    window_year = start_ts.year
    historic_years = [2022, 2023, 2024, 2025]

    def span_mask(year):
        lo = pd.Timestamp(year=year, month=start_ts.month, day=start_ts.day)
        hi = pd.Timestamp(year=year, month=end_ts.month, day=end_ts.day)
        return (host["Date"] >= lo) & (host["Date"] <= hi)

    window = host.loc[span_mask(window_year), value_col]

    historic_counts = {y: int(span_mask(y).sum()) for y in historic_years}
    historic_mask = np.logical_or.reduce([span_mask(y).values for y in historic_years])
    historic = host.loc[historic_mask, value_col]

    U, p = mannwhitneyu(window, historic, alternative="two-sided")

    result = {
        "test": "host_window_vs_historic",
        "metric": value_col,
        "comparison": f"{window_year}-window > historic({'+'.join(map(str, historic_years))}) (one-sided)",
        "n_window": int(window.size),
        "n_historic": int(historic.size),
        "median_window": float(window.median()),
        "median_historic": float(historic.median()),
        "U": float(U),
        "p_value": float(p),
    }
    for y in historic_years:
        result[f"n_historic_{y}"] = historic_counts[y]

    print("\n=== host window vs historic (temporal, host-only) ===")
    print(f"  window ({window_year}, {start[5:]}..{end[5:]}): n={result['n_window']}, "
          f"median={result['median_window']}")
    print(f"  historic per-year counts (same calendar span): {historic_counts}")
    if any(c == 0 for c in historic_counts.values()):
        print("  WARNING: at least one historic year has zero samples in the span")
    print(f"  historic pooled ({'+'.join(map(str, historic_years))}): "
          f"n={result['n_historic']}, median={result['median_historic']}")
    print(f"  Mann-Whitney U (window > historic): U={result['U']}, "
          f"p={result['p_value']:.6e}")

    pd.DataFrame([result]).to_csv(
        output_dir / f"Fig_02_D_stats_window_vs_historic_{value_col}.tsv",
        sep="\t", index=False
    )
    return result


def main():
    # REVIEW ("low_memory"): pandas reads the entire file before inferring types, 
    # guaranteeing consistent dtypes at the cost of higher peak memory
    df = pd.read_csv(project_dir / "Data" / "output" / 
                    "tax_profiles_combined_dereplicated_with_metadata_standardized.tsv", 
                    sep="\t",low_memory=False)

    df["City"] = df["City"].replace({"DFW Airport, TX": "Dallas, TX",
                                 "Arlington, TX": "Dallas, TX"})
    
    df = add_taxon_key(df)

    # add a few categories used for downstream graphing/labeling (sample_status, host_status))
    categorized_df = categorize_as_sample_status(df)
    categorized_df = categorize_as_host_vs_nonhost(categorized_df)
    categorized_df.to_csv(output_dir / "Fig_02_D_categorized_samples.tsv", sep="\t", index=False)

    categorized_df = filter_by_site_continuity(categorized_df) # filter to include only samples with historic sites
    categorized_df.to_csv(output_dir / "Fig_02_D_categorized_samples_filtered.tsv", sep="\t", index=False)



    # create a prevalence table of pre-WC samples ONLY pooled across ALL cities
    rare_viruses_df = find_rare_viruses(categorized_df, tax_level)
    rare_viruses_df.to_csv(output_dir / "Fig_02_D_rare_viruses.tsv", sep="\t", index=False)
    
    rare_set = set(rare_viruses_df[tax_level])
    print(f"Rare {tax_level} found: {len(rare_set)}")

    novel_viruses_df = find_novel_viruses(categorized_df, tax_level)
    novel_viruses_df.to_csv(
        output_dir / "Fig_02_D_novel_viruses.tsv", sep="\t", index=False
    )
    novel_set = set(novel_viruses_df[tax_level])
    print(f"Novel {tax_level} found: {len(novel_set)}")

    scored_df = score_samples(categorized_df, rare_set, novel_set)
    scored_df.to_csv(output_dir / "Fig_02_D_scored_samples.tsv", sep="\t", index=False)


    scored_df["Date"] = pd.to_datetime(scored_df["Date"])

    # statistical tests on unusual-taxa load (sample-level, one-sided)
    test_host_vs_control_window(scored_df)
    test_host_window_vs_historic(scored_df)

    # samples -> all samples per host staus averaged
    weekly_line = (
        scored_df
        .groupby(["host_status", pd.Grouper(key="Date", freq="W-SUN")], as_index=False)
        ["unusual_count"]
        .mean()
    )

    plot_timeseries(
        weekly_line,
        scored_df=scored_df,
        value_col="unusual_count",
        output_path=output_dir / "Fig_02_D_mean_rare-or-novel-taxa_per_sample_timeseries.png"
    )
 
    plot_bar(
        scored_df,
        value_col="unusual_count",
        output_path=output_dir / "Fig_02_D_mean_rare-or-novel-taxa_per_sample_bar.png"
    )

    plot_heatmap(
        scored_df,
        value_col="unusual_count",
        freq="2W",
        output_path=output_dir / "Fig_02_D_unusual_count_heatmap.png"
    )

if __name__ == "__main__":
    main()
