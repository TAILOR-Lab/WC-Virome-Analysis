from numpy import size
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# H3N2, H1N1, and Influenza B
PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "output"
    / "tax_profiles_combined_dereplicated_with_metadata_standardized.tsv"
)

# Single source of truth for every virus in this figure. Each entry maps a
# display label to the taxonomy values that select it, matched at either the
# species or subspecies (type) level. List every alias so alternate namings
# collapse to one label. Insertion order also defines the plot order.
VIRUSES_OF_INTEREST = {
    "Influenza B": {"species": ["s__Betainfluenzavirus influenzae"]},
    "Influenza A H3N2": {"subspecies": ["t__H3N2", "t__Influenza A H3N2"]},
    "Influenza A H1N1": {"subspecies": ["t__H1N1", "t__Influenza A H1N1"]},


    "Coronavirus HKU1": {"subspecies": ["t__Human coronavirus HKU1"]},
    "Coronavirus OC43": {"subspecies": ["t__Human coronavirus OC43"]},
    "Coronavirus 229E": {"subspecies": ["t__Human coronavirus 229E"]},
    "Coronavirus NL63": {"subspecies": ["t__Human coronavirus NL63"]},
}

FIGURE_DIR = PROJECT_DIR / "scripts" / "Fig_02" / "output" / "C"

HOUSTON_CITY = "Houston, TX"

# These are the six Houston sites with the longest sampling histories.
HISTORIC_HOUSTON_SITES = [
    "HOU R5",
    "HOU C1",
    "HOU Z9",
    "HOU J6",
    "HOU S3",
    "HOU B9",
]

# Plot order follows the definition order in VIRUSES_OF_INTEREST so adding a
# virus there is the only edit needed.
VIRUS_ORDER = list(VIRUSES_OF_INTEREST)

# Choose how samples are grouped through time:
# "W" = weekly, "2W" = biweekly, "M" = monthly.
TIME_FREQUENCY = "W"

TIME_LABELS = {
    "W": "weekly",
    "2W": "biweekly",
    "M": "monthly",
}

PLOT_SETTINGS = {
    "share_y": False,
    "show_grid": True,
    "start_y_at_zero": True,
    "figure_dpi": 300,
}

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
    "lines.linewidth": 1.5,
    "lines.markersize": 3,
})

PADDING = 20

WORLD_CUP_START = pd.Timestamp("2026-06-11")
WORLD_CUP_END = pd.Timestamp("2026-07-19")
WORLD_CUP_COLOR = "#f4eee2"

# -----------------------------------------------------------------------------
# Data selection functions
# -----------------------------------------------------------------------------

def select_viruses(df):
    """Label rows matching any virus in VIRUSES_OF_INTEREST and keep them."""
    result = df.copy()

    keep = pd.Series(False, index=result.index)

    for label, criteria in VIRUSES_OF_INTEREST.items():
        match = pd.Series(False, index=result.index)
        for column, values in criteria.items():
            match |= result[column].isin(values)

        result.loc[match, "virus_label"] = label
        keep |= match

    virus_rows = result[keep].copy()

    return virus_rows


def filter_houston(df):
    """Keep samples collected within Houston."""
    houston_df = df[df["City"] == HOUSTON_CITY].copy()
    return houston_df


def select_historic_sites(df):
    """Keep the six long-running Houston wastewater sites."""
    historic_df = df[df["SiteCode"].isin(HISTORIC_HOUSTON_SITES)].copy()
    return historic_df


# -----------------------------------------------------------------------------
# Time-series preparation functions
# -----------------------------------------------------------------------------

def prepare_sample_abundance(all_houston_df, detected_virus_df):
    """
    Create one RPKMF value for every collected Houston sample
    and each virus of interest.

    A collected sample with no detection for a target virus receives zero.
    Dates or sites where no sample was collected are not added.
    """

    # Keep one row for every wastewater sample that was genuinely collected.
    collected_samples = (
        all_houston_df[
            ["sample_ID", "Date", "City", "Site", "SiteCode"]
        ]
        .drop_duplicates(subset="sample_ID")
        .copy()
    )

    collected_samples["Date"] = pd.to_datetime(
        collected_samples["Date"],
        errors="coerce",
    )

    collected_samples = collected_samples.dropna(subset=["Date"])

    # Combine duplicate taxonomy rows belonging to the same sample and virus.
    detected_abundance = (
        detected_virus_df.groupby(
            ["sample_ID", "virus_label"],
            as_index=False,
        )["RPKMF"]
        .sum()
    )

    # Create every collected sample × target-virus combination.
    virus_labels = pd.DataFrame({
        "virus_label": VIRUS_ORDER
    })

    sample_abundance = collected_samples.merge(
        virus_labels,
        how="cross",
    )

    # Attach detected values where they exist.
    sample_abundance = sample_abundance.merge(
        detected_abundance,
        on=["sample_ID", "virus_label"],
        how="left",
    )

    # No matching detection for a collected sample means RPKMF = 0.
    sample_abundance["RPKMF"] = (
        sample_abundance["RPKMF"].fillna(0)
    )

    return sample_abundance


def add_time_period(df, frequency):
    """Assign each sample to monthly, Sunday-start weekly, or biweekly bins."""
    result = df.copy()

    if frequency == "W":
        # W-SAT means the period ends Saturday, so it starts Sunday.
        result["time_period"] = (
            result["Date"]
            .dt.to_period("W-SAT")
            .dt.start_time
        )

    elif frequency == "2W":
        # Use a Sunday anchor to create fixed, non-overlapping 14-day bins.
        anchor_sunday = pd.Timestamp("2022-01-02")

        days_from_anchor = (
            result["Date"].dt.normalize() - anchor_sunday
        ).dt.days

        result["time_period"] = (
            anchor_sunday
            + pd.to_timedelta(
                (days_from_anchor // 14) * 14,
                unit="D",
            )
        )

    elif frequency == "M":
        result["time_period"] = (
            result["Date"]
            .dt.to_period("M")
            .dt.start_time
        )

    else:
        raise ValueError("frequency must be 'W', '2W', or 'M'")

    return result


def summarize_city_time(df, frequency):
    """Calculate Houston's mean RPKMF for each virus and time period."""
    data = add_time_period(df, frequency)

    city_summary = (
        data.groupby(["time_period", "virus_label"], as_index=False)
        .agg(
            mean_RPKMF=("RPKMF", "mean"),
            sample_count=("sample_ID", "nunique"),
            site_count=("SiteCode", "nunique"),
        )
    )

    return city_summary


def summarize_site_time(df, frequency):
    """Calculate mean RPKMF separately for each site, virus, and time period."""
    data = add_time_period(df, frequency)

    site_summary = (
        data.groupby(
            ["SiteCode", "time_period", "virus_label"],
            as_index=False,
        )
        .agg(
            mean_RPKMF=("RPKMF", "mean"),
            sample_count=("sample_ID", "nunique"),
        )
    )

    return site_summary


# -----------------------------------------------------------------------------
# Plotting functions
# -----------------------------------------------------------------------------

def plot_city_panel(city_summary, output_file, time_label):
    """Plot one Houston-wide time-series line for each virus."""
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.axvspan(
        WORLD_CUP_START,
        WORLD_CUP_END,
        color=WORLD_CUP_COLOR,
        zorder=0,
        label="World Cup window",
    )

    for virus in VIRUS_ORDER:
        virus_data = city_summary[city_summary["virus_label"] == virus]
        ax.plot(
            virus_data["time_period"],
            virus_data["mean_RPKMF"],
            marker="o",
            label=virus,
        )

    ax.set_title(f"Houston {time_label} viral signal", pad=PADDING)
    ax.set_xlabel("Date (Month/Year)")
    ax.set_ylabel("Mean RPKMF across Houston samples", labelpad=PADDING)

    # Show one date label every six months and format it as month/year.
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")

    if PLOT_SETTINGS["show_grid"]:
        ax.grid(alpha=0.25)

    if PLOT_SETTINGS["start_y_at_zero"]:
        ax.set_ylim(bottom=0)

    # Place the legend above the plotting area so it does not cover the data.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Key",
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        ncol=4,
        frameon=False,
    )

    # Leave extra room at the top for the shared legend.
    fig.tight_layout(rect=[0, 0, 1, 0.86])

    fig.savefig(
        output_file,
        dpi=PLOT_SETTINGS["figure_dpi"],
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_site_panel(site_summary, output_file, time_label):
    """Plot the three virus trends separately for each historic Houston site."""
    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(14, 12),
        sharex=True,
        sharey=PLOT_SETTINGS["share_y"],
    )

    # Flatten the 3 x 2 axes array so we can loop over sites directly.
    axes = axes.flatten()

    for ax, site in zip(axes, HISTORIC_HOUSTON_SITES):
        site_data = site_summary[site_summary["SiteCode"] == site]

        ax.axvspan(
            WORLD_CUP_START,
            WORLD_CUP_END,
            color=WORLD_CUP_COLOR,
            zorder=0,
            label="World Cup window",
        )

        for virus in VIRUS_ORDER:
            virus_data = site_data[site_data["virus_label"] == virus]
            ax.plot(
                virus_data["time_period"],
                virus_data["mean_RPKMF"],
                marker="o",
                label=virus,
            )

        ax.set_title(site)

        # Show one date label every six months and angle labels for readability.
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")

        if PLOT_SETTINGS["show_grid"]:
            ax.grid(alpha=0.25)

        if PLOT_SETTINGS["start_y_at_zero"]:
            ax.set_ylim(bottom=0)

    # Shared labels keep the six panels visually cleaner.
    fig.supxlabel("Date (Month/Year)", y=0.08)
    fig.supylabel("Mean RPKMF within site", x=0.050)
    fig.suptitle(
        f"{time_label.capitalize()} viral signal at six historic Houston sites",
        y=0.88, size=22
    )

    # Place one shared legend between the title and the subplot panels.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Key",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=4,
        frameon=False,
    )

    # Reserve space for the title, legend, and angled bottom tick labels.
    fig.tight_layout(rect=[0.04, 0.06, 1, 0.90])

    fig.savefig(
        output_file,
        dpi=PLOT_SETTINGS["figure_dpi"],
        bbox_inches="tight",
    )

    plt.close(fig)


# -----------------------------------------------------------------------------
# Director feedback: facet by virus so different-magnitude species are readable.
# One shared helper draws a single virus onto one axes; the two functions below
# reuse it for the combined-panel and individual-figure versions.
# -----------------------------------------------------------------------------

def _draw_virus_axes(ax, summary, virus, color_by=None):
    """Draw one virus onto ax. color_by=None gives a single line (city-wide);
    color_by='SiteCode' gives one colored line per historic site."""
    ax.axvspan(
        WORLD_CUP_START,
        WORLD_CUP_END,
        color=WORLD_CUP_COLOR,
        zorder=0,
        label="World Cup window",
    )

    # This panel shows a single virus, so keep only its rows.
    virus_data = summary[summary["virus_label"] == virus]

    if color_by is None:
        # City-wide view: one trend line for the virus.
        ax.plot(
            virus_data["time_period"],
            virus_data["mean_RPKMF"],
            marker="o",
        )
    else:
        # Site view: loop sites in a fixed order so colors stay stable
        # across every panel (HOU R5 is always the same color, etc.).
        for site in HISTORIC_HOUSTON_SITES:
            group = virus_data[virus_data[color_by] == site]
            ax.plot(
                group["time_period"],
                group["mean_RPKMF"],
                marker="o",
                label=site,
            )

    # Styling below matches the original plot functions exactly.
    ax.set_title(virus)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")

    if PLOT_SETTINGS["show_grid"]:
        ax.grid(alpha=0.25)

    # Per-panel y-floor: each virus autoscales independently, which is what
    # makes the lower-magnitude species visible.
    if PLOT_SETTINGS["start_y_at_zero"]:
        ax.set_ylim(bottom=0)


def plot_virus_facets(summary, output_file, time_label, color_by=None):
    """One panel per virus in a single figure. Each virus keeps its own
    y-scale (share_y is False) so low-magnitude species stay readable."""
    ncols = 2
    # Ceiling division so the grid grows automatically if a virus is added.
    nrows = -(-len(VIRUS_ORDER) // ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(14, 4 * nrows),
        sharex=True,
        sharey=PLOT_SETTINGS["share_y"],
    )
    axes = axes.flatten()

    # Fill panels top-to-bottom, so any blank slots fall at the bottom-right.
    # A full top row lets the centered title sit cleanly above real panels.
    for ax, virus in zip(axes, VIRUS_ORDER):
        _draw_virus_axes(ax, summary, virus, color_by)

    # Hide the leftover blank slots (e.g. 7 viruses in an 8-slot 4x2 grid).
    for ax in axes[len(VIRUS_ORDER):]:
        ax.set_visible(False)

    # sharex only labels the true bottom grid row, so a column whose last panel
    # is a blank would lose its date axis. Re-enable the date labels on the
    # panel directly above each blank to keep both columns labeled.
    for blank in range(len(VIRUS_ORDER), nrows * ncols):
        above = axes[blank - ncols]
        above.tick_params(axis="x", labelbottom=True, rotation=45)
        plt.setp(above.get_xticklabels(), ha="right")

    fig.supxlabel("Date (Month/Year)", y=0.04)
    fig.supylabel("Mean RPKMF", x=0.04)

    panel_top = 0.90
    scope = "historic sites" if color_by else "Houston-wide"

    # The site view carries a two-row key like the Houston site time series (ncol=4 wraps the seven
    # entries onto two stacked rows). That taller block needs headroom above the
    # panels, so the title sits near the top with the key just beneath it. The
    # city view has no key, so its title simply drops close to the panels.
    if color_by:
        title_y, key_y, key_ncol = 0.97, 0.935, 4
    else:
        title_y = panel_top

    fig.suptitle(
        f"{time_label.capitalize()} viral signal by virus ({scope})",
        y=title_y, size=22,
    )

    # Only the site view needs a color key; the city view's single line is
    # already identified by the panel title.
    if color_by:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            title="Key",
            loc="upper center",
            bbox_to_anchor=(0.5, key_y),
            ncol=key_ncol,
            frameon=False,
        )

    fig.tight_layout(rect=[0.04, 0.04, 1, panel_top])
    fig.savefig(
        output_file,
        dpi=PLOT_SETTINGS["figure_dpi"],
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_virus_singles(summary, output_dir, time_label, color_by=None):
    """Save one standalone figure per virus into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for virus in VIRUS_ORDER:
        fig, ax = plt.subplots(figsize=(12, 6))
        _draw_virus_axes(ax, summary, virus, color_by)

        ax.set_xlabel("Date (Month/Year)")
        ax.set_ylabel("Mean RPKMF", labelpad=PADDING)
        if color_by:
            # Place the site key just outside the right edge so it never
            # covers the data (bbox_inches="tight" keeps it in the saved file).
            ax.legend(
                title="Key",
                frameon=False,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
            )

        # Space-to-underscore keeps filenames clean (e.g. "Influenza B").
        safe = virus.replace(" ", "_")
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{time_label}_{safe}.png",
            dpi=PLOT_SETTINGS["figure_dpi"],
            bbox_inches="tight",
        )
        plt.close(fig)


def main():
    # Create the output directory before saving figures or summary tables.
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Convert the short pandas frequency code into readable output text.
    time_label = TIME_LABELS[TIME_FREQUENCY]

    # 1. Load the preprocessed taxonomic abundance table.
    df = pd.read_csv(DATA_FILE, delimiter="\t")
    print(f"Loaded data: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # 2. Keep all Houston rows so we retain every genuinely collected sample.
    houston_df = filter_houston(df)
    print(f"Houston rows retained: {houston_df.shape[0]:,}")

    # 3. Select target-virus detections from within the Houston data.
    virus_df = select_viruses(houston_df)
    print(f"Houston target-virus rows retained: {virus_df.shape[0]:,}")

    # 4. Add zeros for target viruses not detected in collected samples.
    houston_samples = prepare_sample_abundance(
        houston_df,
        virus_df,
    )

    # 5. Build the Houston-wide summary using the selected time frequency.
    city_summary = summarize_city_time(houston_samples, TIME_FREQUENCY)

    # 6. Build summaries for the six historic Houston sites.
    historic_samples = select_historic_sites(houston_samples)
    site_summary = summarize_site_time(historic_samples, TIME_FREQUENCY)

    # 7. Save the intermediate summary tables for quality control and reuse.
    city_summary.to_csv(
        FIGURE_DIR / f"houston_city_{time_label}_influenza.tsv",
        sep="\t",
        index=False,
    )
    site_summary.to_csv(
        FIGURE_DIR / f"houston_historic_sites_{time_label}_influenza.tsv",
        sep="\t",
        index=False,
    )

    # 8. Create the city-level and site-level figures.
    plot_city_panel(
        city_summary,
        FIGURE_DIR / f"Fig_02_C_Houston_city_{time_label}_time_series.png",
        time_label,
    )
    plot_site_panel(
        site_summary,
        FIGURE_DIR / f"Fig_02_C_Houston_site_{time_label}_time_series.png",
        time_label,
    )

    # 9. Director feedback: facet by virus so low-magnitude species stay
    #    visible. City view = single line per panel; site view = sites as colors.
    plot_virus_facets(
        city_summary,
        FIGURE_DIR / f"Fig_02_C_Houston_city_{time_label}_by_virus.png",
        time_label,
    )
    plot_virus_facets(
        site_summary,
        FIGURE_DIR / f"Fig_02_C_Houston_sites_{time_label}_by_virus.png",
        time_label,
        color_by="SiteCode",
    )

    # 10. Individual per-virus figures (city and site views).
    plot_virus_singles(city_summary, FIGURE_DIR / "per_virus_city", time_label)
    plot_virus_singles(
        site_summary,
        FIGURE_DIR / "per_virus_sites",
        time_label,
        color_by="SiteCode",
    )

    print(f"Time grouping: {time_label}")
    print(f"Outputs saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()