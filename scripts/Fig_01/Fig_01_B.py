"""
Fig_01_B.py
===========
Panel B of Figure 1: map of Texas with one dot per sampled city.

Dot size = city population, dot color = host (coral) / non-host (blue).
County boundaries are downloaded live from the US Census TIGER service, so this
script needs an internet connection.

The city list (coordinates, populations, host flags) is hardcoded below and is
NOT wired into fig01_common.py, so scope changes made there do not propagate here.
Re-check this list whenever the sampled cities or the host definition change.

Output:
    output/Fig_01_B_texas_map_population.pdf
"""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

cities = [
    {"name": "El Paso", "lat": 31.8483, "lng": -106.4328, "population": 683012, "host": False},
    {"name": "Houston", "lat": 29.7803, "lng": -95.3863, "population": 2397315, "host": True},
    {"name": "Lubbock", "lat": 33.5689, "lng": -101.8842, "population": 273071, "host": False},
    {"name": "Wichita Falls", "lat": 33.9078, "lng": -98.5299, "population": 101951, "host": False},
    {"name": "Baytown", "lat": 29.7536, "lng": -94.9700, "population": 86561, "host": False},
    {"name": "Humble", "lat": 29.9919, "lng": -95.2657, "population": 16484, "host": False},
    {"name": "Missouri City", "lat": 29.5634, "lng": -95.5383, "population": 77327, "host": False},
    {"name": "Austin", "lat": 30.3023, "lng": -97.7619, "population": 1002632, "host": False},
    {"name": "Brownsville", "lat": 25.9981, "lng": -97.4566, "population": 192957, "host": False},
    {"name": "Waco", "lat": 31.5604, "lng": -97.1881, "population": 147781, "host": False},
    {"name": "Fort Worth", "lat": 32.7811, "lng": -97.3395, "population": 1028117, "host": False},
    {"name": "Palestine", "lat": 31.7562, "lng": -95.6462, "population": 19555, "host": False},
    {"name": "Athens", "lat": 32.2055, "lng": -95.8348, "population": 13870, "host": False},
    {"name": "Dallas", "lat": 32.7939, "lng": -96.7658, "population": 1731625, "host": True},  # Pop: 1329491
    {"name": "Laredo", "lat": 27.5508, "lng": -99.4876, "population": 269515, "host": False},
    {"name": "Katy", "lat": 29.7910, "lng": -95.8268, "population": 28373, "host": False},
    # {"name": "Arlington", "lat": 32.6989, "lng": -97.1253, "population": 402134, "host": True},
    # {"name": "Frisco", "lat": 33.1503, "lng": -96.8199, "population": 236955, "host": False},
    # {"name": "Denton", "lat": 33.2051, "lng": -97.1457, "population": 169431, "host": False},
    # {"name": "DFW", "lat": 32.8971, "lng": -97.0340, "population": 1302868},
]

texas_counties = gpd.read_file("https://www2.census.gov/geo/tiger/TIGER2025/COUNTY/tl_2025_us_county.zip")
texas_counties = texas_counties[texas_counties["STATEFP"] == "48"]  # Texas = STATEFP 48

city_df = gpd.GeoDataFrame(
    cities,
    geometry=gpd.points_from_xy([c["lng"] for c in cities], [c["lat"] for c in cities]),
    crs="EPSG:4326",
)
city_df["color"] = city_df["host"].map({True: "#D85A30", False: "#378ADD"})
city_df["marker_size"] = city_df["population"] / 16000

fig, ax = plt.subplots(figsize=(6, 6))
texas_counties.boundary.plot(ax=ax, color="#654321", linewidth=0.5, alpha=0.7, zorder=1)
city_df.plot(ax=ax, markersize=city_df["marker_size"], color=city_df["color"], zorder=2)

ax.set_title("Wastewater sampling across Texas", fontsize=14, fontfamily="Arial")
plt.axis("off")
plt.tight_layout()
out = OUTPUT_DIR / "Fig_01_B_texas_map_population.pdf"
plt.savefig(out, dpi=600)
print(f"  saved -> {out}")
