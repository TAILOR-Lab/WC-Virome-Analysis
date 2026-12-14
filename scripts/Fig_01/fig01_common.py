"""
fig01_common.py
===============
Shared helpers for the Figure 1 panels (Fig_01A .. Fig_01D).

Every panel script imports from here so that all panels:
  - read the SAME processed table,
  - apply the SAME sample-level filtering (Texas-only for this analysis),
  - use the SAME host / non-host definition,
  - and share one color palette + save routine, so the panels look like one figure.

Input:
    data/output/tax_profiles_combined_dereplicated_with_metadata_standardized.tsv
        (produced by scripts/pre-processing.py; one row per taxonomic hit,
         many rows per sample_ID)

Key conventions (kept consistent with Fig_02 .. Fig_07):
    - PROJECT_DIR is derived from this file's location, so the scripts are portable.
    - figures saved at dpi=600, bbox_inches="tight".
    - host / non-host palette matches Fig_02's LINE_COLORS.
"""

from pathlib import Path
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_TABLE = (
    PROJECT_DIR / "data" / "output"
    / "tax_profiles_combined_dereplicated_with_metadata_standardized.tsv"
)
FIG01_DIR = PROJECT_DIR / "scripts" / "Fig_01"
OUTPUT_DIR = FIG01_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Analysis constants
# --------------------------------------------------------------------------- #
# For Figure 1 we restrict to Texas samples only.
TEXAS_ONLY = True

# Host = World Cup host regions; everything else (in TX) = non-host.
#   Houston:  STRICTLY the city of Houston (suburbs Baytown/Humble/Katy/Missouri City/
#             Spring are treated as non-host).
#   "Dallas": the WC "Dallas" venue is AT&T Stadium in Arlington, so Dallas,
#             Arlington and DFW Airport count as host. Other DFW-metro cities
#             (Fort Worth, Frisco, Denton) are NOT host -- they are treated the
#             same as the Houston suburbs above.
HOST_CITIES_HOUSTON = {"Houston, TX"}
HOST_CITIES_DALLAS = {
    "Dallas, TX", "DFW Airport, TX", "Arlington, TX"
}
HOST_CITIES = HOST_CITIES_HOUSTON | HOST_CITIES_DALLAS

# City normalization applied on load. "DFW Airport" is really Dallas, so we merge
# its samples/sites into Dallas everywhere (affects all panels for consistency).
CITY_RENAME = {"DFW Airport, TX": "Dallas, TX",
               "Arlington, TX": "Dallas, TX"}

# Tournament window (kept consistent with Fig_02).
WC_START = pd.Timestamp("2026-06-11")
WC_END = pd.Timestamp("2026-07-19")

# Site continuity: keep only sites with a real historical baseline, i.e. at least
# MIN_BASELINE_SAMPLES distinct samples collected BEFORE the tournament window.
# Most sites are sampled weekly, so 26 samples ~ 26 weeks (~6 months) of history.
#
# Why: sites stood up for the tournament contribute data to the WC window but not
# to the baseline period. Keeping them would mean the "during" and "before" periods
# are measured on different sets of sites, so an apparent change over time would be
# partly just a change in which sites are being observed.
#
# This is the same rule as Figure_02.filter_by_site_continuity(min_baseline_samples=26),
# so Figures 1, 2 and 3 all use the same site set. Applied in load_full_table(), so
# every Fig_01 panel inherits it -- do not re-filter per panel.
MIN_BASELINE_SAMPLES = 26
SITE_CONTINUITY_FILTER = True

# Shared palette (matches Fig_02 LINE_COLORS).
LINE_COLORS = {"host": "#D85A30", "non-host": "#378ADD"}  # coral / blue

# Per-sample metadata columns we care about.
META_COLS = ["sample_ID", "Site", "City", "Date", "SiteCode", "data_source"]

# Extra columns the loaders attach (see load_full_table).
DERIVED_COLS = ["host_status", "host_region"]


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def sites_with_baseline(df, min_baseline_samples: int = MIN_BASELINE_SAMPLES) -> set:
    """
    SiteCodes with at least `min_baseline_samples` distinct samples collected
    before WC_START (i.e. sites that have a historical baseline to compare against).

    Counts distinct sample_IDs, so it is safe to call on the full many-rows-per-sample
    table as well as on deduplicated metadata.
    """
    pre_wc = df[df["Date"] < WC_START]
    counts = pre_wc.groupby("SiteCode")["sample_ID"].nunique()
    return set(counts[counts >= min_baseline_samples].index)


def load_full_table(
    texas_only: bool = TEXAS_ONLY,
    site_continuity: bool = SITE_CONTINUITY_FILTER,
) -> pd.DataFrame:
    """
    Load the full standardized table (one row per taxonomic hit per sample).
    Parses Date and, if texas_only, keeps only rows whose City ends in ', TX'.
    If site_continuity, drops sites without a historical baseline (see
    MIN_BASELINE_SAMPLES). Adds a 'host_status' column ('host' / 'non-host').
    """
    df = pd.read_csv(DATA_TABLE, sep="\t", low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Normalize city labels (e.g. merge DFW Airport into Dallas) before any
    # filtering, counting, or host classification.
    df["City"] = df["City"].replace(CITY_RENAME)

    if texas_only:
        df = df[df["City"].str.strip().str.endswith(", TX", na=False)].copy()

    # Applied AFTER texas_only so baseline counts reflect the panel's actual scope.
    if site_continuity:
        keep_sites = sites_with_baseline(df)
        df = df[df["SiteCode"].isin(keep_sites)].copy()

    df["host_status"] = df["City"].isin(HOST_CITIES).map(
        {True: "host", False: "non-host"}
    )
    # Finer label: Houston host region vs Dallas(DFW) host region vs non-host.
    df["host_region"] = "non-host"
    df.loc[df["City"].isin(HOST_CITIES_HOUSTON), "host_region"] = "Houston"
    df.loc[df["City"].isin(HOST_CITIES_DALLAS), "host_region"] = "Dallas (DFW)"
    return df


def load_sample_metadata(
    texas_only: bool = TEXAS_ONLY,
    site_continuity: bool = SITE_CONTINUITY_FILTER,
) -> pd.DataFrame:
    """
    Return ONE row per sample_ID with its metadata + host_status.

    The source table has many rows per sample (one per taxonomic hit), so we
    deduplicate on sample_ID. Use this for anything that counts samples/sites.
    """
    df = load_full_table(texas_only=texas_only, site_continuity=site_continuity)
    return dedup_samples(df)


def dedup_samples(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sample_ID, keeping only the metadata + derived columns."""
    keep = [c for c in META_COLS if c in df.columns] + DERIVED_COLS
    return (
        df[keep]
        .drop_duplicates(subset="sample_ID")
        .reset_index(drop=True)
    )


def save_fig(fig, name: str, dpi: int = 600):
    """Save a matplotlib figure into Fig_01/output at publication dpi."""
    out = OUTPUT_DIR / name
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"  saved -> {out}")
    return out


# --------------------------------------------------------------------------- #
# Cohort summary
# --------------------------------------------------------------------------- #
# The totals quoted in README.md are GENERATED from these functions, never typed
# by hand -- hand-typed totals go stale every time the data or the filters change.
# Regenerate with:  python3 fig01_common.py --update-readme
README_PATH = FIG01_DIR / "README.md"
AUTOGEN_BEGIN = "<!-- BEGIN AUTOGEN:cohort -->"
AUTOGEN_END = "<!-- END AUTOGEN:cohort -->"


def _counts(meta: pd.DataFrame) -> dict:
    """samples / sites / cities / host / non-host for a one-row-per-sample table."""
    by_status = meta["host_status"].value_counts()
    return {
        "samples": int(meta["sample_ID"].nunique()),
        "sites": int(meta["SiteCode"].nunique()),
        "cities": int(meta["City"].nunique()),
        "host": int(by_status.get("host", 0)),
        "non_host": int(by_status.get("non-host", 0)),
    }


def cohort_summary(texas_only: bool = TEXAS_ONLY) -> dict:
    """
    The numbers describing the Figure 1 cohort, both before and after the
    site-continuity filter, from a SINGLE read of the source table.

    Returns {"filtered": {...}, "unfiltered": {...}}; "filtered" is what the
    panels actually plot (load_full_table applies the filter by default).
    """
    df = load_full_table(texas_only=texas_only, site_continuity=False)
    meta_all = dedup_samples(df)
    kept = sites_with_baseline(df)
    meta_kept = meta_all[meta_all["SiteCode"].isin(kept)]
    return {"filtered": _counts(meta_kept), "unfiltered": _counts(meta_all)}


def render_cohort_block(stats: dict | None = None) -> str:
    """Markdown for the README's generated totals block."""
    s = stats if stats is not None else cohort_summary()
    f, u = s["filtered"], s["unfiltered"]
    return (
        f"- Current totals: **{f['samples']:,} TX samples · {f['sites']} sites · "
        f"{f['cities']} cities** (host {f['host']:,} / non-host {f['non_host']:,}).\n"
        f"- The site-continuity filter drops {u['sites'] - f['sites']} of {u['sites']} "
        f"sites, {u['cities'] - f['cities']} of {u['cities']} cities and "
        f"{u['samples'] - f['samples']:,} of {u['samples']:,} samples before any panel runs."
    )


def update_readme(stats: dict | None = None, path: Path = README_PATH) -> bool:
    """Rewrite the AUTOGEN block in README.md. Returns True if the file changed."""
    text = path.read_text()
    if AUTOGEN_BEGIN not in text or AUTOGEN_END not in text:
        raise SystemExit(f"{path} is missing the {AUTOGEN_BEGIN}/{AUTOGEN_END} markers")
    head, rest = text.split(AUTOGEN_BEGIN, 1)
    _, tail = rest.split(AUTOGEN_END, 1)
    new = f"{head}{AUTOGEN_BEGIN}\n{render_cohort_block(stats)}\n{AUTOGEN_END}{tail}"
    if new == text:
        return False
    path.write_text(new)
    return True


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Print the Figure 1 cohort totals (and optionally sync README.md)."
    )
    ap.add_argument(
        "--update-readme",
        action="store_true",
        help="rewrite the generated totals block in scripts/Fig_01/README.md",
    )
    args = ap.parse_args()

    stats = cohort_summary()
    print(render_cohort_block(stats))
    if args.update_readme:
        changed = update_readme(stats)
        print(f"  {'updated' if changed else 'already current'} -> {README_PATH}")
