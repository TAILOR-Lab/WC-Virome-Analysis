World Cup Virome Analysis
=========================

This repository contains the code, data, and analysis pipelines for:

*Wastewater Metagenomic Virome Analysis of the 2026 World Cup in Texas*  
**Authors**: Ryan King Perez, Harihara Prakash, Dustin Jaynes, Phil Huang, Jennifer Deegan, Loren Hopkins, Matt Ross, Marissa Minor, Katelyn Payne, Tulin Ayvaz, Justin R. Clark, Eric Boerwinkle, Michael J. Tisza, Anthony W. Maresso

**Status**: *Under review at Microbiology Spectrum*

This codebase is under active development and may change over time.
Please refer to the tagged release [`v1.0release`](https://github.com/TAILOR-Lab/WC-Virome-Analysis/releases/tag/) for the exact version used in the manuscript.

We use hybrid-capture sequencing of wastewater to monitor viruses across Texas municipalities before and during the 2026 FIFA World Cup (tournament window June 11th to July 19th, 2026). The project integrates data preparation, a tiered human-virus filter (all viruses, human-infecting, human-pathogenic), and the scripts for Figures 1 and 2.

Repository Structure
--------------------
```
WC-WW-Analysis/
├── scripts/
│   ├── filter_human_viruses.py    # Build the human-infecting and human-pathogen tables
│   ├── environment.yml            # Conda environment (WC-WW)
│   ├── Fig_01/                    # Figure 1: cohort, map, taxonomy tree, sampling timeline
│   └── Fig_02/                    # Figure 2: composition across summers, viral signal, rare taxa
├── results/human_filter/          # Curated species calls (the one input that cannot be regenerated)
├── List-of-Cities-Played.xlsx     # Tournament schedule used for the Figure 1D timeline
└── data/                          # Input tables (not included; available upon request)
```

**1. Data Preparation**
-----------------------
**Folders**: *scripts/*, *results/human_filter/*

Builds the three versions of the table every figure reads in.

- `filter_human_viruses.py`: filters at the species level in three steps. (1) Candidate list: a species with a human host in Virus-Host DB, unless ICTV lists only non-vertebrate hosts, or whose name contains a human cue and no animal term. (2) Manual curation of each candidate into `Human-infecting` and `Human-pathogen` (documented to cause human disease, from literature review). (3) Keep every row of the retained species.
- `results/human_filter/human_filter_species_manual_check.tsv`: the manual calls for each of the 283 candidate species (`species`, `Human-pathogen`, `Human-infecting`, `kept_by_step`). `kept_by_step` records how a species entered the candidate list: `1 Virus-Host DB human` or `3 name cue` (step 2, the ICTV veto, only removes species). This file is the one input that cannot be regenerated.

Datasets produced:

| Dataset | Species |
|---|---|
| All viruses | 1,346 |
| Human-infecting | 267 |
| Human-pathogen | 102 |

**2. Figure 1**
---------------
**Folder**: *scripts/Fig_01/*

Cohort overview. One script per panel, with shared scope and host/non-host logic in `fig01_common.py`.

- `Fig_01_A.py`: samples per site and per city, colored host / non-host.
- `Fig_01_B.py`: map of Texas, one dot per city sized by population (needs internet for Census county shapes).
- `Fig_01_C_prep.py` then `Fig_01_C_species_tree.R`: heat tree of the viral taxonomy (metacoder).
- `Fig_01_D.py`: host / non-host sampling vs Texas game days during the tournament.

Outputs (in `scripts/Fig_01/output/`):
- `Fig_01_A_samples_per_site.png`, `Fig_01_A_samples_per_city.png`
- `Fig_01_B_texas_map_population.pdf`
- `Fig_01_C_heat_tree_family.png`
- `Fig_01_D_timeline.png`
- Backing `.tsv` tables for each panel

**3. Figure 2**
---------------
**Folder**: *scripts/Fig_02/*

Composition of the wastewater virome across summers and the World Cup window.

- `Fig_02_A_B.py`: panel A (NMDS of Bray-Curtis dissimilarity, with PERMANOVA) and panel B (S26-vs-historical Bray-Curtis boxplots, with Mann-Whitney tests). Set `DATASET` at the top to `"all"`, `"human_infecting"` or `"human_pathogen"` (main figure).
- `Fig_02_C.py`: monthly viral signal in Houston by virus. Set `TIME_FREQUENCY` at the top (`"M"` for the monthly panel).
- `Fig_02_D.py`: rare-taxon load over time, host vs non-host cities.

Outputs (in `scripts/Fig_02/output/`):
- `A_B_<DATASET>/`: `Fig_02_A_subspecies.png`, `Fig_02_B_subspecies.png`, `Fig_02_A_B_combined_subspecies.png`, plus the statistics tables (`Fig_02_B_mann_whitney_subspecies.tsv`, `summer_permanova_permdisp_subspecies.tsv`, `pairwise_permanova_permdisp_subspecies.tsv`)
- `C/`: `Fig_02_C_Houston_city_<freq>_by_virus.png` and related time series
- `D/`: `Fig_02_D_mean_rare-or-novel-taxa_per_sample_timeseries.png` and related tables

Running
-------
```bash
conda env create -f scripts/environment.yml && conda activate WC-WW

cd scripts/Fig_01
python Fig_01_A.py
python Fig_01_B.py
python Fig_01_C_prep.py && Rscript Fig_01_C_species_tree.R
python Fig_01_D.py

cd ../Fig_02
python Fig_02_A_B.py      # edit DATASET to run the other two datasets
python Fig_02_C.py        # edit TIME_FREQUENCY for weekly vs monthly
python Fig_02_D.py
```

Dependencies (Project-Wide)
---------------------------
- Python 3.13
- pandas, numpy, scipy, scikit-learn, scikit-bio, statsmodels, matplotlib, openpyxl
- Geospatial: geopandas (Figure 1B)
- R: metacoder, ggplot2, scales (Figure 1C)


Citation
--------
If using this codebase, please cite:

King Perez, R., et al. *Wastewater Metagenomic Virome Analysis of the 2026 World Cup in Texas*. (Manuscript in review, Microbiology Spectrum)

Contact
-------
Author: Ryan King Perez  
Lab: Maresso Lab, Baylor College of Medicine

License
-------
This repository is released under the MIT License. See [`LICENSE`](LICENSE) for details.
