"""
Fig_01_A.py
========================
Panel A of Figure 1: how many sites we sampled, and how many samples came from
each site.

Output:
    output/Fig_01_A_samples_per_site.png    -- horizontal bar, one bar per site
    output/Fig_01_A_site_sample_summary.tsv -- table backing the per-site figure
    output/Fig_01_A_samples_per_city.png    -- samples + #sites per city
    output/Fig_01_A_city_summary.tsv        -- table backing the per-city figure
"""

import matplotlib.pyplot as plt

from fig01_common import load_sample_metadata, save_fig, OUTPUT_DIR, LINE_COLORS


def build_site_summary(meta):
    """One row per site: sample count, city, host_status. Sorted by count."""
    summary = (
        meta.groupby(["SiteCode", "City", "host_status"], as_index=False)
        .agg(n_samples=("sample_ID", "nunique"))
        .sort_values("n_samples", ascending=True)
        .reset_index(drop=True)
    )
    return summary


def plot_samples_per_site(summary, n_sites, n_samples):
    """Horizontal bar chart, one bar per site, colored by host / non-host."""
    colors = summary["host_status"].map(LINE_COLORS)

    # Height scales with number of sites so labels never overlap.
    fig, ax = plt.subplots(figsize=(7, max(6, 0.22 * len(summary))))
    ax.barh(summary["SiteCode"], summary["n_samples"], color=colors, height=0.7)

    # Count label at the end of each bar.
    for y, n in enumerate(summary["n_samples"]):
        ax.text(n + max(summary["n_samples"]) * 0.01, y, str(n),
                va="center", ha="left", fontsize=6)

    ax.set_xlabel("Number of samples", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")

    ax.set_ylabel("Site code", fontsize=12)
    ax.set_title(
        f"Samples per site  (n = {n_sites} sites, {n_samples} samples, Texas)",
        fontsize=12,
    )
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(-1, len(summary))  # headroom so top/bottom bars aren't clipped

    # Legend for host / non-host.
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=LINE_COLORS["host"], label="Host Cities"),
        plt.Rectangle((0, 0), 1, 1, color=LINE_COLORS["non-host"], label="Non-host Cities"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=10, frameon=False)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def build_city_summary(meta):
    """One row per city: sample count, #sites, host_status. Sorted by samples."""
    summary = (
        meta.groupby(["City", "host_status"], as_index=False)
        .agg(n_samples=("sample_ID", "nunique"), n_sites=("SiteCode", "nunique"))
        .sort_values("n_samples", ascending=True)
        .reset_index(drop=True)
    )
    return summary


def plot_samples_per_city(summary):
    """
    Per-city view: bar length = #samples (colored host/non-host),
    with the #sites for that city annotated in parentheses.
    """
    colors = summary["host_status"].map(LINE_COLORS)

    fig, ax = plt.subplots(figsize=(7, max(4, 0.34 * len(summary))))
    ax.barh(summary["City"], summary["n_samples"], color=colors, height=0.72)

    xmax = summary["n_samples"].max()
    for y, (n, s) in enumerate(zip(summary["n_samples"], summary["n_sites"])):
        ax.text(n + xmax * 0.01, y, f"{n}  ({s} site{'s' if s != 1 else ''})",
                va="center", ha="left", fontsize=12, fontweight="bold")

    ax.set_xlabel("Number of samples", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")

    ax.set_ylabel("City", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Samples and sites per city  (n = {len(summary)} cities, Texas)", fontsize=12
    )
    ax.tick_params(axis="y", labelsize=12)

    for label in ax.get_yticklabels():
        label.set_fontweight("bold")

    ax.set_xlim(0, xmax * 1.18)
    ax.set_ylim(-1, len(summary))

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=LINE_COLORS["host"], label="Host Cities"),
        plt.Rectangle((0, 0), 1, 1, color=LINE_COLORS["non-host"], label="Non-host Cities"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=12, frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def main():
    meta = load_sample_metadata()
    n_sites = meta["SiteCode"].nunique()
    n_samples = meta["sample_ID"].nunique()
    n_cities = meta["City"].nunique()
    print(f"Cities: {n_cities}   Sites: {n_sites}   Samples: {n_samples}")

    # --- by site ---
    site_summary = build_site_summary(meta)
    site_summary.to_csv(OUTPUT_DIR / "Fig_01_A_site_sample_summary.tsv", sep="\t", index=False)
    fig_site = plot_samples_per_site(site_summary, n_sites, n_samples)
    save_fig(fig_site, "Fig_01_A_samples_per_site.png")

    # --- by city ---
    city_summary = build_city_summary(meta)
    city_summary.to_csv(OUTPUT_DIR / "Fig_01_A_city_summary.tsv", sep="\t", index=False)
    fig_city = plot_samples_per_city(city_summary)
    save_fig(fig_city, "Fig_01_A_samples_per_city.png")


if __name__ == "__main__":
    main()
