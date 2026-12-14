"""
Fig_01_D.py
===================
Panel D of Figure 1: sampling activity vs World Cup game days, mid-2026.

Three horizontal lines share one date x-axis (2026-06-11 .. 2026-07-19):
    line 3 (top):    host samples      -- bubble per collection day, size = # samples
    line 2 (middle): non-host samples  -- bubble per collection day, size = # samples
    line 1 (bottom): TX game days      -- bubble per day, size = # games (Dallas + Houston)

Output:
    output/Fig_01_D_timeline.png
    output/Fig_01_D_daily_counts.tsv   -- host/non-host samples per day
    output/Fig_01_D_tx_game_days.tsv   -- Texas game days used
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from fig01_common import (
    load_sample_metadata, save_fig, OUTPUT_DIR, LINE_COLORS,
    WC_START, WC_END, PROJECT_DIR,
)

GAMES_XLSX = PROJECT_DIR / "List-of-Cities-Played.xlsx"
TX_VENUES = {"Dallas", "Houston"}
GAME_COLOR = "#2E7D32"  # green, distinct from host/non-host

# y positions for the three lines.
Y_HOST, Y_NONHOST, Y_GAMES = 2.4, 2.0, 1.6


def daily_sample_counts(meta):
    """Samples per day per host_status, restricted to the tournament window."""
    m = meta.copy()
    m["Date"] = pd.to_datetime(m["Date"], errors="coerce")
    m = m[(m["Date"] >= WC_START) & (m["Date"] <= WC_END)]
    counts = (
        m.groupby([m["Date"].dt.normalize(), "host_status"])["sample_ID"]
        .nunique()
        .rename("n")
        .reset_index()
    )
    return counts


def tx_game_days():
    """Texas (Dallas + Houston) game days within the window; count games/day."""
    g = pd.read_excel(GAMES_XLSX)
    g["Date"] = pd.to_datetime(g["Date"], errors="coerce")
    g = g[g["Team/Stadium"].isin(TX_VENUES)]
    g = g[(g["Date"] >= WC_START) & (g["Date"] <= WC_END)]
    per_day = (
        g.groupby(g["Date"].dt.normalize())
        .agg(n_games=("Team/Stadium", "size"),
             venues=("Team/Stadium", lambda s: ", ".join(sorted(set(s)))))
        .reset_index()
    )
    return per_day


def plot_timeline(counts, games):
    fig, ax = plt.subplots(figsize=(11, 3.4))

    host = counts[counts["host_status"] == "host"]
    non = counts[counts["host_status"] == "non-host"]

    # bubble area scale (points^2 per sample / game)
    k = 22

    ax.scatter(host["Date"], [Y_HOST] * len(host), s=host["n"] * k,
               color=LINE_COLORS["host"], alpha=0.8, edgecolor="white", linewidth=0.5, clip_on=False)
    ax.scatter(non["Date"], [Y_NONHOST] * len(non), s=non["n"] * k,
               color=LINE_COLORS["non-host"], alpha=0.8, edgecolor="white", linewidth=0.5, clip_on=False)
    ax.scatter(games["Date"], [Y_GAMES] * len(games), s=games["n_games"] * k,
               color=GAME_COLOR, alpha=0.85, edgecolor="white", linewidth=0.5, marker="o", clip_on=False)

    # faint guide lines
    for y in (Y_HOST, Y_NONHOST, Y_GAMES):
        ax.axhline(y, color="0.9", linewidth=0.8, zorder=0)

    ax.set_yticks([Y_HOST, Y_NONHOST, Y_GAMES])
    ax.set_yticklabels(["Host samples", "Non-host samples", "TX game days"], fontsize=10)
    ax.set_ylim(0.4, 3.6)
    #ax.set_ylim(1.3, 2.7)

    ax.set_xlim(WC_START, WC_END)
    # ax.set_xlim(
    #     WC_START - pd.Timedelta(days=1),
    #     WC_END + pd.Timedelta(days=1)
    # )
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_minor_locator(mdates.DayLocator())
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("2026", fontsize=11)
    ax.set_title("Sampling activity vs Texas World Cup game days", fontsize=12)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    # bubble-size legend (representative counts)
    for n in (1, 5, 10):
        ax.scatter([], [], s=n * k, color="0.5", alpha=0.6,
                   edgecolor="white", linewidth=0.5, label=f"{n} samples")
    ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=8,
              frameon=False, title="bubble size", title_fontsize=8, labelspacing=1.2)

    fig.tight_layout()
    return fig


def main():
    meta = load_sample_metadata()
    counts = daily_sample_counts(meta)
    games = tx_game_days()

    counts.to_csv(OUTPUT_DIR / "Fig_01_D_daily_counts.tsv", sep="\t", index=False)
    games.to_csv(OUTPUT_DIR / "Fig_01_D_tx_game_days.tsv", sep="\t", index=False)
    print(f"days with samples: {counts['Date'].nunique()}   "
          f"host rows: {(counts.host_status=='host').sum()}   "
          f"non-host rows: {(counts.host_status=='non-host').sum()}")
    print(f"TX game days: {len(games)} (total games {games['n_games'].sum()})")

    fig = plot_timeline(counts, games)
    save_fig(fig, "Fig_01_D_timeline.png")


if __name__ == "__main__":
    main()
