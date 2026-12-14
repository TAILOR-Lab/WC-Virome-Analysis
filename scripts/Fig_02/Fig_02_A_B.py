"""
Fig_02_A_B.py: panels A (NMDS) and B (Bray-Curtis boxplots) of the composition-across-summers figure.
Set DATASET below to run on all / human-infecting / human-pathogenic viruses.

Summer analysis script
The goal of this script is to investigate the compositionality of
wastewater samples across summers.

Questions to investigate:
    - filter for samples within the tournament window
    - check distribution of samples per city and site
    - look at alpha diversity: did the number of viral taxa change?
    - look at beta diversity: did the community structure change?
    - distance from historical baseline: compare summers using BC diss and ordination
    - if differences seen, which viruses are driving the observed shifts?

Logic of the code:
    - load the normalized data
    - filter for samples within the date window
    - set a taxonomic level
    - create a sample-by-virus RPKMF matrix
    - calculate BC dissimilarity between samples

"""
#--------------------------------------------------------------------
from operator import index
from itertools import combinations
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import chi2, mannwhitneyu
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from sklearn.manifold import MDS
from skbio import DistanceMatrix
from skbio.stats.distance import permanova, permdisp
from statsmodels.stats.multitest import multipletests

#--------------------------------------------------------------------
project_dir = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------
# Choose the input table. Change DATASET to re-run on another dataset:
#   "all"             every virus captured
#   "human_infecting" human-infecting viruses
#   "human_pathogen"  documented human-pathogenic viruses (main figure)
# Results go to output/A_B_<DATASET>/, so the three runs never overwrite each other.
DATASET = "human_pathogen"
# --------------------------------------------------------------------
INPUT_TABLES = {
    "all": "tax_profiles_combined_dereplicated_with_metadata_standardized.tsv",
    "human_infecting": "tax_profiles_combined_dereplicated_with_metadata_standardized_human_infecting.tsv",
    "human_pathogen": "tax_profiles_combined_dereplicated_with_metadata_standardized_human_pathogen.tsv",
}
out_dir = Path(__file__).resolve().parent / "output" / f"A_B_{DATASET}"
out_dir.mkdir(parents=True, exist_ok=True)


def row_normalize(df_wide):
    """
    Normalize each row (sample) so that the sum of abundances equals 1.

    Example:
        sample_ID | E. coli       | Norovirus
        ----------|---------------|----------
        SampleA   | 12.3/16.8=0.73| 4.5/16.8=0.27
        SampleB   | 7.1/7.1=1.0   | 0.0
    """
    taxa_cols = df_wide.columns.drop("sample_ID")  # assumes no metadata columns
    row_totals = df_wide[taxa_cols].sum(axis=1)  # axis=1 means sum across columns (rows)
    df_norm = df_wide.copy()
    df_norm[taxa_cols] = df_wide[taxa_cols].div(row_totals, axis=0)  # divide each value by its row total
    return df_norm


# DEBUG: I will need to use the full taxonomic list, not JUST species or subspecies, 
# but from kingdom down to the desired taxonomic level
TAXONOMIC_LEVEL = "subspecies"
TAXA_PREFIX = {
    "kingdom":    "k__",
    "phylum":     "p__",
    "tclass":     "c__",
    "order":      "o__",
    "family":     "f__",
    "genus":      "g__",
    "species":    "s__",
    "subspecies": "t__",
}
PREFIX = TAXA_PREFIX[TAXONOMIC_LEVEL]

LONGITUDINAL_SITES = [
    "HOU R5",
    "HOU C1",
    "HOU Z9",
    "HOU J6",
    "HOU S3",
    "HOU B9",
]

# for debugging purposes
COMPLETE_SUMMERS = [
    "S22",
    "S23",
    "S24",
    "S25",
    "S26",
]

SUMMER_COLORS = {
    "S22": "#003f5c",
    "S23": "#a14e9a",
    "S24": "#f9596f",
    "S25": "#ff7a47",
    "S26": "#ffa600",
}

DRAW_NMDS_ELLIPSES = True
RANDOM_STATE = 69
N_PERMUTATIONS = 999
#--------------------------------------------------------------------
# DEBUG: currently excluding samples on July 31st (may want to use actual pd.Timestamp boundaries rather than strings)
def summer_label(d):
    windows = [
        (pd.Timestamp("2022-06-01"), pd.Timestamp("2022-07-31"), "S22"),
        (pd.Timestamp("2023-06-01"), pd.Timestamp("2023-07-31"), "S23"),
        (pd.Timestamp("2024-06-01"), pd.Timestamp("2024-07-31"), "S24"),
        (pd.Timestamp("2025-06-01"), pd.Timestamp("2025-07-31"), "S25"),
        (pd.Timestamp("2026-06-01"), pd.Timestamp("2026-07-31"), "S26"),
    ]

    for start, end, label in windows:
        if start <= d <= end:
            return label

    return None

def compute_bray_curtis_matrix(df_matrix):
    """
    Compute sample-by-sample Bray-Curtis dissimilarity from a
    normalized sample-by-virus abundance matrix.

    Input dataframe should look like:
        sample_ID | virus_1 | virus_2 | virus_3 | ...

    Returns:
        Bray-Curtis distance matrix with sample_IDs as rows and columns.
    """

    # Save sample IDs
    sample_ids = df_matrix["sample_ID"]

    # Keep only viral abundance columns
    X = df_matrix.drop(columns=["sample_ID"])

    # Safety: replace missing values with zero
    X = X.fillna(0)

    # Remove samples with no viral signal
    nonzero_rows = X.sum(axis=1) > 0
    X = X.loc[nonzero_rows]
    sample_ids = sample_ids.loc[nonzero_rows]

    # Compute pairwise Bray-Curtis distances
    bc_array = squareform(pdist(X.values, metric="braycurtis"))

    # Convert back to readable dataframe
    bc_df = pd.DataFrame(
        bc_array,
        index=sample_ids,
        columns=sample_ids
    )

    bc_df.index.name = "sample_ID"

    return bc_df

def plot_summer_sampling_heatmap(df, output_path, site_col="SiteCode", summer_col="Summer", sample_col="sample_ID", title="Summer sampling coverage by site"):
    """
    Visualize the number of unique samples collected from each site
    during each summer.

    Parameters
    ----------
    df : pandas.DataFrame
        Long-format dataframe containing sample metadata and taxonomic rows.

    output_path : str or pathlib.Path
        Location where the heatmap PNG will be saved.

    site_col : str
        Column identifying the sampling site.

    summer_col : str
        Column containing summer labels such as S22, S23, and S24.

    sample_col : str
        Column containing unique sample identifiers.

    title : str
        Figure title.

    Returns
    -------
    pandas.DataFrame
        Site-by-summer table containing unique sample counts.
    """

    required_columns = {site_col, summer_col, sample_col}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Keep only rows with usable site, summer, and sample information.
    plotting_df = df.dropna(
        subset=[site_col, summer_col, sample_col]
    ).copy()

    # Count each sample only once within its site and summer.
    sample_counts = (
        plotting_df
        .groupby([site_col, summer_col])[sample_col]
        .nunique()
        .reset_index(name="n_samples")
    )

    # Convert from long format to a site-by-summer matrix.
    coverage_matrix = (
        sample_counts
        .pivot(
            index=site_col,
            columns=summer_col,
            values="n_samples"
        )
        .fillna(0)
        .astype(int)
    )

    # Keep summers in chronological order.
    coverage_matrix = coverage_matrix.reindex(
        sorted(coverage_matrix.columns),
        axis=1
    )

    # Put sites with the greatest overall coverage near the top.
    coverage_matrix = coverage_matrix.loc[
        coverage_matrix.sum(axis=1).sort_values(
            ascending=False
        ).index
    ]

    figure_height = max(5, 0.35 * len(coverage_matrix))

    fig, ax = plt.subplots(
        figsize=(8, figure_height),
        constrained_layout=True
    )

    image = ax.imshow(
        coverage_matrix.values,
        aspect="auto"
    )

    ax.set_xticks(range(len(coverage_matrix.columns)))
    ax.set_xticklabels(coverage_matrix.columns)

    ax.set_yticks(range(len(coverage_matrix.index)))
    ax.set_yticklabels(coverage_matrix.index)

    ax.set_xlabel("Summer")
    ax.set_ylabel("Sampling site")
    ax.set_title(title)

    # Write the sample count inside each cell.
    for row_index in range(coverage_matrix.shape[0]):
        for column_index in range(coverage_matrix.shape[1]):
            count = coverage_matrix.iloc[
                row_index, column_index
            ]

            ax.text(
                column_index,
                row_index,
                str(count),
                ha="center",
                va="center"
            )

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Number of samples")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return coverage_matrix

def create_taxon_id(df, taxonomic_level):
    """
    Create an unambiguous taxon identifier for the selected level.

    For species:
        genus | species

    For subspecies:
        species | subspecies
    """

    if taxonomic_level == "species":
        return (
            df["genus"]
            + "|"
            + df["species"]
        )

    elif taxonomic_level == "subspecies":
        return (
            df["species"]
            + "|"
            + df["subspecies"]
        )

    else:
        raise ValueError(
            "create_taxon_id currently supports only "
            "'species' and 'subspecies'."
        )

def compute_site_bray_curtis(df_relative, sample_metadata, site_code):
    """
    Compute a Bray-Curtis dissimilarity matrix for one sampling site.

    Parameters
    ----------
    df_relative : pandas.DataFrame
        Relative-abundance matrix with one row per sample and one
        column per taxon.

    sample_metadata : pandas.DataFrame
        One-row-per-sample metadata table containing sample_ID
        and SiteCode.

    site_code : str
        Site to analyze, such as "HOU B9".

    Returns
    -------
    pandas.DataFrame
        Square Bray-Curtis matrix containing only samples from
        the selected site.
    """

    # Find the sample IDs belonging to the selected site.
    site_sample_ids = sample_metadata.loc[
        sample_metadata["SiteCode"] == site_code,
        "sample_ID"
    ]

    # Select those samples from the relative-abundance matrix.
    site_matrix = df_relative[
        df_relative["sample_ID"].isin(site_sample_ids)
    ].copy()

    expected_samples = site_sample_ids.nunique()
    observed_samples = site_matrix["sample_ID"].nunique()

    if expected_samples != observed_samples:
        raise ValueError(
            f"{site_code}: metadata contains {expected_samples} samples, "
            f"but the abundance matrix contains {observed_samples}."
        )

    # Compute distances only among samples from this site.
    site_bc = compute_bray_curtis_matrix(site_matrix)

    return site_bc

def compute_nmds(bc_matrix, random_state=RANDOM_STATE):
    """
    Convert a precomputed Bray-Curtis dissimilarity matrix into
    two-dimensional NMDS coordinates.

    Parameters
    ----------
    bc_matrix : pandas.DataFrame
        Square sample-by-sample Bray-Curtis dissimilarity matrix.

    random_state : int
        Seed used to make the result reproducible.

    Returns
    -------
    coordinates : pandas.DataFrame
        One row per sample with NMDS1 and NMDS2 coordinates.

    stress : float
        Measure of how well the two-dimensional configuration
        represents the original dissimilarities.
    """

    nmds = MDS(
        n_components=2,
        metric_mds=False,
        metric="precomputed",
        random_state=random_state,
        n_init=25, # run NMDS from n_init different starting arrangements and retain the best result
        max_iter=1000,
        init="random"
    )

    coordinates_array = nmds.fit_transform(
        bc_matrix.values
    )

    coordinates = pd.DataFrame(
        coordinates_array,
        index=bc_matrix.index,
        columns=["NMDS1", "NMDS2"]
    ).reset_index()

    return coordinates, nmds.stress_

def add_group_ellipse(ax, x, y, edgecolor, n_std=1.5):
    """
    Draw an ellipse representing the center and spread of a
    two-dimensional group of points.

    Parameters
    ----------
    ax : matplotlib Axes
        Plot on which the ellipse will be drawn.

    x, y : array-like
        Coordinates for one group, such as one summer.

    edgecolor : color
        Color used for the ellipse outline.

    n_std : float
        Controls how large the ellipse is relative to the group's
        observed spread.
    """

    x = np.asarray(x)
    y = np.asarray(y)

    # At least three points are needed for a meaningful ellipse.
    if len(x) < 3:
        return

    # Describe how the x and y coordinates vary together.
    covariance = np.cov(x, y)

    # Find the major and minor directions of that variation.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # Sort from the largest direction of variation to the smallest.
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # prevent really small negatives from causing invalid square roots
    eigenvalues = np.clip(eigenvalues, a_min=0, a_max=None)

    # Calculate the rotation angle of the main direction.
    angle = np.degrees(
        np.arctan2(
            eigenvectors[1, 0],
            eigenvectors[0, 0]
        )
    )

    # Convert variation into ellipse width and height.
    width = 2 * n_std * np.sqrt(eigenvalues[0])
    height = 2 * n_std * np.sqrt(eigenvalues[1])

    ellipse = Ellipse(
        xy=(x.mean(), y.mean()),
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=edgecolor,
        linewidth=1.5,
        alpha=0.8
    )

    ax.add_patch(ellipse)

def plot_nmds_by_summer(nmds_coordinates, sample_metadata, site_code, stress, output_path, draw_ellipses=False):
    """
    Merge NMDS coordinates with metadata and plot samples colored by summer.
    """

    site_metadata = sample_metadata[
        sample_metadata["SiteCode"] == site_code
    ].copy()

    plot_df = nmds_coordinates.merge(
        site_metadata,
        on="sample_ID",
        how="left"
    )

    if plot_df["Summer"].isna().any():
        raise ValueError(
            f"{site_code}: some NMDS samples are missing summer metadata."
        )

    fig, ax = plt.subplots(
        figsize=(7, 6),
        constrained_layout=True
    )

    for summer, summer_df in plot_df.groupby("Summer"):

        points = ax.scatter(
            summer_df["NMDS1"],
            summer_df["NMDS2"],
            label=summer,
            s=60,
            alpha=0.8
        )

        if draw_ellipses:
            point_color = points.get_facecolor()[0]

            add_group_ellipse(
                ax=ax,
                x=summer_df["NMDS1"],
                y=summer_df["NMDS2"],
                edgecolor=point_color
            )

    ax.set_xlabel("NMDS1")
    ax.set_ylabel("NMDS2")
    ax.set_title(
        f"{site_code}: viral composition across summers\n"
        f"NMDS stress = {stress:.3f}"
    )

    ax.legend(
        title="Summer",
        frameon=False
    )

    ax.axhline(0, linewidth=0.5, alpha=0.3)
    ax.axvline(0, linewidth=0.5, alpha=0.3)

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return plot_df

def test_summer_composition(bc_matrix, sample_metadata, site_code, permutations=N_PERMUTATIONS, random_state=RANDOM_STATE):
    """
    Run PERMANOVA and PERMDISP for summer differences within one site.

    Both tests use the original Bray-Curtis distance matrix.

    PERMANOVA:
        Tests whether summer groups differ in compositional location.

    PERMDISP:
        Tests whether summer groups differ in within-group dispersion.
    """

    # Convert the pandas Bray-Curtis table into scikit-bio's
    # DistanceMatrix object.
    distance_matrix = DistanceMatrix(
        data=np.ascontiguousarray(
            bc_matrix.to_numpy(dtype=float)
        ),
        ids=bc_matrix.index.astype(str).tolist() # The ids tell scikit-bio which sample corresponds to each row and column
    )

    # Build a metadata table indexed by sample_ID.
    # Scikit-bio uses these index labels to match metadata rows
    # to the correct distance-matrix samples.
    grouping_metadata = (
        sample_metadata[
            ["sample_ID", "Summer"]
        ]
        .drop_duplicates(subset="sample_ID")
        .set_index("sample_ID")
    )

    grouping_metadata.index = grouping_metadata.index.astype(str)

    # Confirm that every distance-matrix sample has summer metadata.
    missing_ids = (
        set(distance_matrix.ids)
        - set(grouping_metadata.index)
    )

    if missing_ids:
        raise ValueError(
            f"{site_code}: missing summer metadata for "
            f"{sorted(missing_ids)}"
        )

    # Overall PERMANOVA across all complete summers at this site.
    permanova_result = permanova(
        distmat=distance_matrix,
        grouping=grouping_metadata,
        column="Summer",
        permutations=permutations,
        seed=random_state
    )

    # Overall PERMDISP across all complete summers at this site.
    #
    # test="centroid" asks whether summers differ in their average
    # distance from their respective group centroids.
    permdisp_result = permdisp(
        distmat=distance_matrix,
        grouping=grouping_metadata,
        column="Summer",
        test="centroid",
        permutations=permutations,
        seed=random_state
    )

    # Scikit-bio reports pseudo-F but not PERMANOVA R² directly.
    n_samples = int(permanova_result["sample size"])
    n_groups = int(permanova_result["number of groups"])
    pseudo_f = float(permanova_result["test statistic"])

    permanova_r2 = 1 / (
        1
        + (n_samples - n_groups)
        / ((n_groups - 1) * pseudo_f)
    )

    result = {
        "SiteCode": site_code,
        "n_samples": n_samples,
        "n_summers": n_groups,

        "PERMANOVA_pseudo_F": pseudo_f,
        "PERMANOVA_R2": permanova_r2,
        "PERMANOVA_p_value": float(
            permanova_result["p-value"]
        ),

        "PERMDISP_F": float(
            permdisp_result["test statistic"]
        ),
        "PERMDISP_p_value": float(
            permdisp_result["p-value"]
        ),

        "permutations": permutations
    }

    return result

def pairwise_permanova_permdisp(bc_matrix, sample_metadata, site_code, permutations=N_PERMUTATIONS, random_state=RANDOM_STATE):
    """
    Run PERMANOVA and PERMDISP separately for every pair of summers
    within one sampling site.

    Holm correction is applied separately to:
        1. the pairwise PERMANOVA p-values
        2. the pairwise PERMDISP p-values

    Example comparisons:
        S22 vs S23
        S22 vs S24
        S22 vs S25
        ...
    """

    # Create one-row-per-sample metadata indexed by sample ID.
    grouping_metadata = (
        sample_metadata[
            ["sample_ID", "Summer"]
        ]
        .drop_duplicates(subset="sample_ID")
        .set_index("sample_ID")
    )

    grouping_metadata.index = grouping_metadata.index.astype(str)

    # Identify which summers are present in this site's matrix.
    site_sample_ids = bc_matrix.index.astype(str)

    summers = sorted(
        grouping_metadata.loc[
            site_sample_ids,
            "Summer"
        ].unique()
    )

    pairwise_results = []

    # Generate every unique pair of summers.
    for summer_1, summer_2 in combinations(summers, 2):

        # Find samples belonging to only these two summers.
        pair_sample_ids = grouping_metadata[
            grouping_metadata["Summer"].isin(
                [summer_1, summer_2]
            )
        ].index

        # Keep only IDs that are actually present in this site's
        # Bray-Curtis matrix.
        pair_sample_ids = [
            sample_id
            for sample_id in pair_sample_ids
            if sample_id in site_sample_ids
        ]

        # Subset the full Bray-Curtis matrix to this pair.
        pair_bc = bc_matrix.loc[
            pair_sample_ids,
            pair_sample_ids
        ]

        pair_distance_matrix = DistanceMatrix(
            data=np.ascontiguousarray(
                pair_bc.to_numpy(dtype=float)
            ),
            ids=pair_bc.index.astype(str).tolist()
        )

        pair_metadata = grouping_metadata.loc[
            list(pair_distance_matrix.ids)
        ]

        permanova_result = permanova(
            distmat=pair_distance_matrix,
            grouping=pair_metadata,
            column="Summer",
            permutations=permutations,
            seed=random_state
        )


        # pairwise PERMDISP - had to remove due to too little S26 samples
        # permdisp_result = permdisp(
        #     distmat=pair_distance_matrix,
        #     grouping=pair_metadata,
        #     column="Summer",
        #     test="centroid",
        #     permutations=permutations,
        #     seed=random_state
        # )

        # current patch
        n_pair_samples = pair_distance_matrix.shape[0]

        permdisp_result = permdisp(
            distmat=pair_distance_matrix,
            grouping=pair_metadata,
            column="Summer",
            test="centroid",
            permutations=permutations,
            method="eigh",
            dimensions=min(10, n_pair_samples - 1),
            seed=random_state
        )

        n_samples = int(
            permanova_result["sample size"]
        )

        n_groups = int(
            permanova_result["number of groups"]
        )

        pseudo_f = float(
            permanova_result["test statistic"]
        )

        r2 = 1 / (
            1
            + (n_samples - n_groups)
            / ((n_groups - 1) * pseudo_f)
        )

        pairwise_results.append(
            {
                "SiteCode": site_code,
                "Summer_1": summer_1,
                "Summer_2": summer_2,
                "n_samples": n_samples,
                "PERMANOVA_pseudo_F": pseudo_f,
                "PERMANOVA_R2": r2,
                "PERMANOVA_p_value_raw": float(
                    permanova_result["p-value"]
                ),

                "PERMDISP_F": float(
                    permdisp_result["test statistic"]
                ),
                "PERMDISP_p_value_raw": float(
                    permdisp_result["p-value"]
                ),

                "permutations": permutations
            }
        )
    # Collect the six raw p-values for this site.
    raw_p_values = [
        result["PERMANOVA_p_value_raw"]
        for result in pairwise_results
    ]

    # Apply Holm correction across the six comparisons.
    reject_null, adjusted_p_values, _, _ = multipletests(
        raw_p_values,
        alpha=0.05,
        method="holm"
    )

    # Add the corrected results back into each comparison dictionary.
    for result, adjusted_p, reject in zip(
        pairwise_results,
        adjusted_p_values,
        reject_null
    ):
        result["PERMANOVA_p_value_Holm"] = float(adjusted_p)
        result["PERMANOVA_significant_after_Holm"] = bool(reject)

    raw_permdisp_p_values = [
        result["PERMDISP_p_value_raw"]
        for result in pairwise_results
    ]

    permdisp_reject, permdisp_adjusted_p_values, _, _ = multipletests(
        raw_permdisp_p_values,
        alpha=0.05,
        method="holm"
    )

    for result, adjusted_p, reject in zip(
        pairwise_results,
        permdisp_adjusted_p_values,
        permdisp_reject
    ):
        result["PERMDISP_p_value_Holm"] = float(adjusted_p)
        result["PERMDISP_significant_after_Holm"] = bool(reject)

    return pairwise_results

def extract_bray_curtis_pairs(bc_matrix, sample_metadata, site_code, focal_summer="S26"):
    """
    Convert one site's square Bray-Curtis matrix into a long table
    containing one row per unique sample pair.

    Retains only:
        - Historical-Historical comparisons
        - S26-Historical comparisons

    Excludes:
        - duplicate matrix entries
        - self-comparisons
        - S26-S26 comparisons
    """

    # Create a lookup table:
    # sample_ID -> summer label
    metadata_lookup = (
        sample_metadata[
            ["sample_ID", "Summer"]
        ]
        .drop_duplicates(subset="sample_ID")
        .set_index("sample_ID")
    )

    metadata_lookup.index = metadata_lookup.index.astype(str)

    # Ensure matrix IDs are strings so they match the metadata index.
    sample_ids = bc_matrix.index.astype(str).tolist()

    pair_rows = []

    # i identifies the first sample.
    for i in range(len(sample_ids)):

        # Starting at i + 1 keeps only the upper triangle.
        # This avoids self-comparisons and duplicate pairs.
        for j in range(i + 1, len(sample_ids)):

            sample_1 = sample_ids[i]
            sample_2 = sample_ids[j]

            summer_1 = metadata_lookup.loc[
                sample_1,
                "Summer"
            ]

            summer_2 = metadata_lookup.loc[
                sample_2,
                "Summer"
            ]

            # Panel B compares different summers.
            # Exclude pairs where both samples came from the same summer.
            if summer_1 == summer_2:
                continue

            bray_curtis = bc_matrix.loc[
                sample_1,
                sample_2
            ]

            # One S26 sample compared with one historical sample.
            if (
                (summer_1 == focal_summer)
                !=
                (summer_2 == focal_summer)
            ):
                comparison_type = "S26-Historical"

            # Both samples come from historical summers.
            elif (
                summer_1 != focal_summer
                and summer_2 != focal_summer
            ):
                comparison_type = "Historical-Historical"

            # Both samples are S26, so this is not part of Panel B.
            else:
                continue

            pair_rows.append(
                {
                    "SiteCode": site_code,
                    "sample_1": sample_1,
                    "sample_2": sample_2,
                    "summer_1": summer_1,
                    "summer_2": summer_2,
                    "Bray_Curtis": float(bray_curtis),
                    "comparison_type": comparison_type,
                }
            )

    return pd.DataFrame(pair_rows)
    
def summarize_bray_curtis_by_summer_pair(bray_curtis_pairs, summer_order=COMPLETE_SUMMERS):
    """
    Summarize sample-level Bray-Curtis distances into one row per:

        site × summer pair

    Each output row contains the median and mean Bray-Curtis
    distance across all sample pairs connecting those two summers.
    """

    required_columns = {
        "SiteCode",
        "summer_1",
        "summer_2",
        "Bray_Curtis",
    }

    missing_columns = (
        required_columns
        - set(bray_curtis_pairs.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    summary_input = bray_curtis_pairs.copy()

    # Safety check: Panel B should contain only between-summer pairs.
    summary_input = summary_input[
        summary_input["summer_1"]
        != summary_input["summer_2"]
    ].copy()

    summer_rank = {
        summer: rank
        for rank, summer in enumerate(summer_order)
    }

    def order_summer_pair(row):
        """
        Put each pair in chronological order so:

            S22-S26 and S26-S22

        become the same summer pair.
        """

        summer_1 = row["summer_1"]
        summer_2 = row["summer_2"]

        if (
            summer_rank[summer_1]
            <= summer_rank[summer_2]
        ):
            return pd.Series(
                [summer_1, summer_2]
            )

        return pd.Series(
            [summer_2, summer_1]
        )

    summary_input[
        ["Summer_1", "Summer_2"]
    ] = summary_input.apply(
        order_summer_pair,
        axis=1
    )

    # Classify each summer comparison.
    summary_input["comparison_type"] = np.where(
        (
            (summary_input["Summer_1"] == "S26")
            | (summary_input["Summer_2"] == "S26")
        ),
        "S26-Historical",
        "Historical-Historical"
    )

    summer_pair_summary = (
        summary_input
        .groupby(
            [
                "SiteCode",
                "Summer_1",
                "Summer_2",
                "comparison_type",
            ],
            as_index=False
        )
        .agg(
            n_sample_pairs=(
                "Bray_Curtis",
                "size"
            ),
            median_Bray_Curtis=(
                "Bray_Curtis",
                "median"
            ),
            mean_Bray_Curtis=(
                "Bray_Curtis",
                "mean"
            ),
        )
    )

    summer_pair_summary["summer_pair"] = (
        summer_pair_summary["Summer_1"]
        + " vs "
        + summer_pair_summary["Summer_2"]
    )

    return summer_pair_summary


def test_panel_b_mann_whitney(summer_pair_summary):
    """
    Compare S26-Historical versus Historical-Historical summer-pair
    median Bray-Curtis values separately within each site.

    The test is the unpaired Wilcoxon rank-sum test, implemented as
    SciPy's Mann-Whitney U test. Holm correction is applied across
    the six site-level tests.
    """

    results = []

    for site_code in LONGITUDINAL_SITES:
        site_data = summer_pair_summary[
            summer_pair_summary["SiteCode"] == site_code
        ]

        historical_values = site_data.loc[
            site_data["comparison_type"] == "Historical-Historical",
            "median_Bray_Curtis"
        ].dropna().to_numpy()

        s26_values = site_data.loc[
            site_data["comparison_type"] == "S26-Historical",
            "median_Bray_Curtis"
        ].dropna().to_numpy()

        if len(historical_values) == 0 or len(s26_values) == 0:
            raise ValueError(
                f"{site_code}: missing values for the Panel B "
                "Mann-Whitney comparison."
            )

        test_result = mannwhitneyu(
            s26_values,
            historical_values,
            alternative="greater",
            method="auto"
        )

        results.append(
            {
                "SiteCode": site_code,
                "n_S26_Historical": len(s26_values),
                "n_Historical_Historical": len(historical_values),
                "S26_Historical_median": float(np.median(s26_values)),
                "Historical_Historical_median": float(
                    np.median(historical_values)
                ),
                "median_difference": float(
                    np.median(s26_values)
                    - np.median(historical_values)
                ),
                "Mann_Whitney_U": float(test_result.statistic),
                # Rank-biserial r rescales the U statistic onto -1..+1:
                # +1 means every S26-Historical pair is more dissimilar
                # than every Historical-Historical pair, 0 means no
                # tendency either way. This is an effect size, so unlike
                # the p-value it does not shrink with the small number of
                # summer pairs available per site.
                "rank_biserial_r": float(
                    2.0 * test_result.statistic
                    / (len(s26_values) * len(historical_values))
                    - 1.0
                ),
                "p_value_raw": float(test_result.pvalue),
            }
        )

    raw_p_values = [
        result["p_value_raw"]
        for result in results
    ]

    reject_null, adjusted_p_values, _, _ = multipletests(
        raw_p_values,
        alpha=0.05,
        method="holm"
    )

    for result, adjusted_p, reject in zip(
        results,
        adjusted_p_values,
        reject_null
    ):
        result["p_value_Holm"] = float(adjusted_p)
        result["significant_after_Holm"] = bool(reject)

    return pd.DataFrame(results)


def significance_label(p_value):
    """Convert a p-value into a compact significance label."""

    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"

def format_p_value(p_value):
    """
    Format p-values compactly for figure annotations.
    """

    if p_value < 0.001:
        return "<.001"

    return f"{p_value:.3f}".lstrip("0")

def draw_nmds_site_axis(ax, site_data, site_statistics, site_code, summer_colors=SUMMER_COLORS, draw_ellipses=False):
    """
    Draw one site's NMDS results on an existing matplotlib axis.
    """

    for summer in COMPLETE_SUMMERS:

        summer_data = site_data[
            site_data["Summer"] == summer
        ]

        if summer_data.empty:
            continue

        color = summer_colors[summer]

        ax.scatter(
            summer_data["NMDS1"],
            summer_data["NMDS2"],
            label=summer,
            color=color,
            s=42,
            alpha=0.8,
            edgecolors="none"
        )

        # Draw an ellipse around this summer's NMDS points.
        if draw_ellipses:
            add_group_ellipse(
                ax=ax,
                x=summer_data["NMDS1"],
                y=summer_data["NMDS2"],
                edgecolor=color
            )

    stress_values = (
        site_data["NMDS_stress"]
        .dropna()
        .unique()
    )

    site_statistics_row = site_statistics[
        site_statistics["SiteCode"] == site_code
    ]

    if site_statistics_row.empty:
        raise ValueError(
            f"{site_code}: no overall PERMANOVA statistics found."
        )

    site_statistics_row = site_statistics_row.iloc[0]

    permanova_r2 = float(
        site_statistics_row["PERMANOVA_R2"]
    )

    permanova_p = float(
        site_statistics_row["PERMANOVA_p_value"]
    )

    #if len(stress_values) > 0:
    if 0 > 0:
        stress = stress_values[0]

        title = (
            f"{site_code}\n"
            f"Stress={stress:.3f} | "
            f"R²={permanova_r2:.2f} | "
            f"p={format_p_value(permanova_p)}"
        )

    else:
        title = (
            f"{site_code}\n"
            f"R²={permanova_r2:.2f} | "
            f"p={format_p_value(permanova_p)}"
        )

    ax.set_title(title)
    ax.set_xlabel("NMDS1")
    ax.set_ylabel("NMDS2")

    ax.axhline(
        0,
        linewidth=0.5,
        alpha=0.25
    )

    ax.axvline(
        0,
        linewidth=0.5,
        alpha=0.25
    )


def plot_figure_4_panel_a(nmds_data, statistics_summary, output_path):
    """
    Create Panel A as a 2 × 3 grid of site-specific NMDS plots.
    """

    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(13, 9),
        constrained_layout=True
    )

    axes = axes.flatten()

    for axis_index, site_code in enumerate(
        LONGITUDINAL_SITES
    ):
        site_data = nmds_data[
            nmds_data["SiteCode"] == site_code
        ]

        draw_nmds_site_axis(
            ax=axes[axis_index],
            site_data=site_data,
            site_statistics=statistics_summary,
            site_code=site_code,
            draw_ellipses=DRAW_NMDS_ELLIPSES
        )

    # this places one legend outside the entire six-panel grid
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=7,
            markerfacecolor=SUMMER_COLORS[summer],
            markeredgecolor="none",
            label=summer
        )
        for summer in COMPLETE_SUMMERS
    ]

    fig.legend(
        handles=legend_handles,
        title="Summer",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False
    )

    fig.suptitle(
        "Viral community composition across summers",
        fontsize=16
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# Each small dot means: One median Bray–Curtis value for one site × summer pairing.
def draw_panel_b_axis(
    ax,
    summer_pair_summary,
    panel_b_statistics=None
):
    """
    Draw Panel B using grouped boxplots with the underlying
    summer-pair median Bray-Curtis values overlaid.

    Each dot represents one site × summer-pair median.
    """

    comparison_types = [
        "Historical-Historical",
        "S26-Historical",
    ]

    comparison_labels = {
        "Historical-Historical": "Historical–Historical (S22-S25)",
        "S26-Historical": "S26–Historical (S26 vs S22-S25)",
    }

    comparison_colors = {
        "Historical-Historical": "#7A7A7A",
        "S26-Historical": SUMMER_COLORS["S26"],
    }

    offsets = {
        "Historical-Historical": -0.18,
        "S26-Historical": 0.18,
    }

    site_positions = np.arange(
        len(LONGITUDINAL_SITES)
    )

    legend_handles = []

    for comparison_type in comparison_types:

        color = comparison_colors[
            comparison_type
        ]

        boxplot_values = []
        boxplot_positions = []

        for site_index, site_code in enumerate(
            LONGITUDINAL_SITES
        ):

            group_data = summer_pair_summary[
                (
                    summer_pair_summary["SiteCode"]
                    == site_code
                )
                &
                (
                    summer_pair_summary[
                        "comparison_type"
                    ]
                    == comparison_type
                )
            ]

            values = group_data[
                "median_Bray_Curtis"
            ].to_numpy()

            if len(values) == 0:
                continue

            center_x = (
                site_index
                + offsets[comparison_type]
            )

            boxplot_values.append(values)
            boxplot_positions.append(center_x)

            # Overlay the actual summer-pair medians.
            if len(values) == 1:
                jitter = np.array([0.0])
            else:
                jitter = np.linspace(
                    -0.045,
                    0.045,
                    len(values)
                )

            ax.scatter(
                center_x + jitter,
                values,
                color=color,
                s=42,
                alpha=0.85,
                zorder=3
            )

        boxplot = ax.boxplot(
            boxplot_values,
            positions=boxplot_positions,
            widths=0.26,
            patch_artist=True,
            showfliers=False,
            medianprops={
                "color": "black",
                "linewidth": 2
            },
            whiskerprops={
                "color": "black",
                "linewidth": 1
            },
            capprops={
                "color": "black",
                "linewidth": 1
            },
            boxprops={
                "edgecolor": "black",
                "linewidth": 1
            }
        )

        for box in boxplot["boxes"]:
            box.set_facecolor(color)
            box.set_alpha(0.30)

        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="s",
                linestyle="none",
                markersize=8,
                markerfacecolor=color,
                markeredgecolor="black",
                alpha=0.5,
                label=comparison_labels[
                    comparison_type
                ]
            )
        )

    # Add one significance bracket per site. The bracket compares
    # the four S26-Historical summer-pair medians with the six
    # Historical-Historical summer-pair medians.
    if panel_b_statistics is not None:
        for site_index, site_code in enumerate(LONGITUDINAL_SITES):
            site_result = panel_b_statistics[
                panel_b_statistics["SiteCode"] == site_code
            ]

            if site_result.empty:
                continue

            site_result = site_result.iloc[0]
            adjusted_p = float(site_result["p_value_Holm"])

            site_values = summer_pair_summary.loc[
                summer_pair_summary["SiteCode"] == site_code,
                "median_Bray_Curtis"
            ].dropna()

            if site_values.empty:
                continue

            y_max = float(site_values.max())
            bracket_y = min(0.965, y_max + 0.06)
            tick_height = 0.018

            x_left = site_index + offsets["Historical-Historical"]
            x_right = site_index + offsets["S26-Historical"]

            ax.plot(
                [x_left, x_left, x_right, x_right],
                [
                    bracket_y - tick_height,
                    bracket_y,
                    bracket_y,
                    bracket_y - tick_height
                ],
                color="black",
                linewidth=1
            )

            ax.text(
                (x_left + x_right) / 2,
                bracket_y + 0.0001,
                significance_label(adjusted_p),
                ha="center",
                va="bottom",
                fontsize=10
            )

    ax.set_xticks(site_positions)
    ax.set_xticklabels(
        LONGITUDINAL_SITES
    )

    ax.set_ylabel(
        "Median Bray–Curtis dissimilarity\n"
        "for each summer pair"
    )

    ax.set_xlabel("Sampling site")

    ax.set_ylim(
        bottom=0,
        top=1
    )

    ax.legend(
        handles=legend_handles,
        title="Summer comparison",
        frameon=False,
        loc="lower left"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

def plot_figure_4_panel_b(
    summer_pair_summary,
    panel_b_statistics,
    output_path
):
    """
    Create standalone Figure 4 Panel B.
    """

    fig, ax = plt.subplots(
        figsize=(13, 5),
        constrained_layout=True
    )

    draw_panel_b_axis(
        ax=ax,
        summer_pair_summary=summer_pair_summary,
        panel_b_statistics=panel_b_statistics
    )

    ax.set_title(
        "S26-to-history dissimilarity versus "
        "historical year-to-year dissimilarity"
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_combined_figure_4(
    nmds_data,
    summer_pair_summary,
    statistics_summary,
    panel_b_statistics,
    output_path
):
    """
    Create the complete Figure 4.

    Panel A:
        Six site-specific NMDS plots with a shared legend.

    Panel B:
        Summer-pair median Bray-Curtis comparisons.
    """

    fig = plt.figure(
        figsize=(15, 14),
        constrained_layout=True
    )

    # Four columns:
    # - first three columns hold NMDS plots
    # - final narrow column holds the shared summer legend
    grid = fig.add_gridspec(
        nrows=3,
        ncols=4,
        width_ratios=[1, 1, 1, 0.28],
        height_ratios=[1, 1, 1.05]
    )

    # Panel A: six NMDS axes.
    nmds_axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[1, 2]),
    ]

    for axis_index, site_code in enumerate(
        LONGITUDINAL_SITES
    ):
        site_data = nmds_data[
            nmds_data["SiteCode"] == site_code
        ]

        draw_nmds_site_axis(
            ax=nmds_axes[axis_index],
            site_data=site_data,
            site_statistics=statistics_summary,
            site_code=site_code,
            draw_ellipses=DRAW_NMDS_ELLIPSES
        )

    # Dedicated blank axis for the Panel A legend.
    legend_axis = fig.add_subplot(
        grid[0:2, 3]
    )

    legend_axis.axis("off")

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=7,
            markerfacecolor=SUMMER_COLORS[summer],
            markeredgecolor="none",
            label=summer
        )
        for summer in COMPLETE_SUMMERS
    ]

    legend_axis.legend(
        handles=legend_handles,
        title="Summer",
        loc="center left",
        frameon=False,
        bbox_to_anchor=(1.01, 0.5)
    )

    # Panel B spans the complete bottom row,
    # including the space below the legend column.
    panel_b_axis = fig.add_subplot(
        grid[2, :]
    )

    draw_panel_b_axis(
        ax=panel_b_axis,
        summer_pair_summary=summer_pair_summary,
        panel_b_statistics=panel_b_statistics
    )

    # Panel labels.
    nmds_axes[0].text(
        -0.22,
        1.15,
        "A",
        transform=nmds_axes[0].transAxes,
        fontsize=18,
        fontweight="bold"
    )

    panel_b_axis.text(
        -0.04,
        1.12,
        "B",
        transform=panel_b_axis.transAxes,
        fontsize=18,
        fontweight="bold"
    )

    fig.suptitle(
        "Wastewater viral community composition "
        "across Houston summers",
        fontsize=18
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)



def main():
    # Load the complete standardized taxonomic table.
    df = pd.read_csv(
        project_dir / "Data" / "output" /
        INPUT_TABLES[DATASET],
        sep="\t",
        low_memory=False
    )

    # Convert the Date column from text into pandas datetime values.
    df["Date"] = pd.to_datetime(df["Date"])

    # Label each taxonomic row according to its summer window.
    df["Summer"] = df["Date"].apply(summer_label)

    # Keep only rows belonging to one of the defined summer windows.
    df_summer = df[df["Summer"].notna()].copy()

    # Visualize sampling coverage across every site in the dataset.
    coverage_all_sites = plot_summer_sampling_heatmap(
        df=df_summer,
        output_path=out_dir / "summer_sampling_coverage_all_sites.png",
        title="Summer sampling coverage across all sites"
    )

    # Save the numeric table used to create the heatmap.
    coverage_all_sites.to_csv(
        out_dir / "summer_sampling_coverage_all_sites.tsv",
        sep="\t"
    )

    # After examining overall coverage, retain Houston for this analysis.
    df_houston_summer = df_summer[
        df_summer["City"] == "Houston, TX"
    ].copy()

    # Create a second heatmap focused only on Houston sites.
    coverage_houston = plot_summer_sampling_heatmap(
        df=df_houston_summer,
        output_path=out_dir / "summer_sampling_coverage_houston.png",
        title="Summer sampling coverage across Houston sites"
    )

    # Save the Houston site-by-summer count table.
    coverage_houston.to_csv(
        out_dir / "summer_sampling_coverage_houston.tsv",
        sep="\t"
    )

    # Save the long-format Houston summer data.
    df_houston_summer.to_csv(
        out_dir / "houston_summer_taxonomic_rows.tsv",
        sep="\t",
        index=False
    )

    # Retain only Houston sites with historical coverage across complete summers.
    df_longitudinal = df_houston_summer[
        df_houston_summer["SiteCode"].isin(LONGITUDINAL_SITES)
        & df_houston_summer["Summer"].isin(COMPLETE_SUMMERS)
    ].copy()

    # Save only Houston sites with historical coverage across complete summers
    df_longitudinal.to_csv(
        out_dir / "houston_longitudinal_summer_taxonomic_rows.tsv",
        sep="\t",
        index=False
    )

    # Create taxon IDs based on the selected taxonomic level.
    df_longitudinal["taxon_id"] = create_taxon_id(
        df_longitudinal,
        TAXONOMIC_LEVEL
    )

    # Collapse the data by sample and taxon ID (summing RPKMF values).
    df_collapsed = (
        df_longitudinal
        .groupby(
            ["sample_ID", "taxon_id"],
            as_index=False # keep sample_ID & taxon_ID as columns
        )["RPKMF"]
        .sum()
    )

    # collapse from long format to wide format (sample_ID as rows, taxon_ID as columns)
    df_matrix = (
        df_collapsed
        .pivot(
            index="sample_ID",
            columns="taxon_id",
            values="RPKMF"
        )
        .fillna(0)
        .reset_index()
    )

    df_matrix.to_csv(
        out_dir / f"sample_by_taxon_{TAXONOMIC_LEVEL}.tsv",
        sep="\t",
        index=False
    )

    # create a sample metadata table with one row per sample

    metadata_columns = [
        "sample_ID",
        "City",
        "Site",
        "SiteCode",
        "Summer",
        "Date",
        "data_source",
        "source_file",
        "metadata_file",
    ]

    metadata_columns = [
        column for column in metadata_columns
        if column in df_longitudinal.columns
    ]

    sample_metadata = (
        df_longitudinal[metadata_columns]
        .drop_duplicates(subset="sample_ID")
        .copy()
    )

    sample_metadata.to_csv(
        out_dir / "sample_metadata_longitudinal.tsv",
        sep="\t",
        index=False
    )

    # normalize each sample so its abundances sum to 1
    df_relative = row_normalize(df_matrix)

    df_relative.to_csv(
        out_dir / f"sample_by_taxon_{TAXONOMIC_LEVEL}_relative.tsv",
        sep="\t",
        index=False
    )


    # ---------------------------------------------------------------
    # - Selects only that site's samples from the relative-abundance matrix.
    # - Computes that site's Bray–Curtis matrix.
    # - Runs NMDS on that site's Bray–Curtis matrix.
    # - Calculates that site's stress value.
    # - Merges that site's NMDS coordinates with that site's metadata.
    # - Groups the merged rows by Summer only for plotting.
    # - Saves one NMDS figure for that site, with points colored by S22–S25.

    site_test_results = []
    all_pairwise_results = []
    all_nmds_results = []
    all_bray_curtis_pairs = []
    for site_code in LONGITUDINAL_SITES:
        site_bc = compute_site_bray_curtis(
            df_relative=df_relative,
            sample_metadata=sample_metadata,
            site_code=site_code
        )


        # Convert this site's square Bray-Curtis matrix into
        # one row per unique sample pair for Panel B.
        site_bray_curtis_pairs = extract_bray_curtis_pairs(
            bc_matrix=site_bc,
            sample_metadata=sample_metadata,
            site_code=site_code,
            focal_summer="S26"
        )

        all_bray_curtis_pairs.append(
            site_bray_curtis_pairs
        )

        site_statistics = test_summer_composition(
            bc_matrix=site_bc,
            sample_metadata=sample_metadata,
            site_code=site_code
        )

        site_test_results.append(site_statistics)

        print(site_statistics)

        safe_site_name = site_code.replace(" ", "_")

        site_bc.to_csv(
            out_dir /
            f"bray_curtis_{safe_site_name}_{TAXONOMIC_LEVEL}.tsv",
            sep="\t"
        )

        nmds_coordinates, stress = compute_nmds(site_bc)

        nmds_coordinates.to_csv(
            out_dir /
            f"nmds_coordinates_{safe_site_name}_{TAXONOMIC_LEVEL}.tsv",
            sep="\t",
            index=False
        )

        nmds_with_metadata = plot_nmds_by_summer(
            nmds_coordinates=nmds_coordinates,
            sample_metadata=sample_metadata,
            site_code=site_code,
            stress=stress,
            output_path=(
                out_dir /
                f"nmds_{safe_site_name}_{TAXONOMIC_LEVEL}.png"
            ),
            draw_ellipses=DRAW_NMDS_ELLIPSES
        )

        # Add the site's NMDS stress to every sample row.
        nmds_with_metadata["NMDS_stress"] = stress

        # Keep this site's NMDS data for the combined Panel A figure.
        all_nmds_results.append(
            nmds_with_metadata[
                [
                    "sample_ID",
                    "SiteCode",
                    "Summer",
                    "NMDS1",
                    "NMDS2",
                    "NMDS_stress",
                ]
            ].copy()
        )

        nmds_with_metadata.to_csv(
            out_dir /
            f"nmds_coordinates_with_metadata_{safe_site_name}_{TAXONOMIC_LEVEL}.tsv",
            sep="\t",
            index=False
        )

        print(
            site_code,
            "Bray-Curtis shape:",
            site_bc.shape,
            "NMDS stress:",
            stress
        ) # Stress: How much disagreement remains between the Bray–Curtis relationships and the final two-dimensional arrangement?

        pairwise_site_results = pairwise_permanova_permdisp(
            bc_matrix=site_bc,
            sample_metadata=sample_metadata,
            site_code=site_code
        )

        print(pairwise_site_results)

        all_pairwise_results.extend(pairwise_site_results)

    # Combine NMDS results from all six sites into one table.
    combined_nmds_results = pd.concat(
        all_nmds_results,
        ignore_index=True
    )

    combined_nmds_results.to_csv(
        out_dir /
        f"Fig_02_A_nmds_data_{TAXONOMIC_LEVEL}.tsv",
        sep="\t",
        index=False
    )

    # Combine Panel B distances from all six sites.
    combined_bray_curtis_pairs = pd.concat(
        all_bray_curtis_pairs,
        ignore_index=True
    )

    combined_bray_curtis_pairs.to_csv(
        out_dir /
        f"Fig_02_B_bray_curtis_data_{TAXONOMIC_LEVEL}.tsv",
        sep="\t",
        index=False
    )

    statistics_summary = pd.DataFrame(site_test_results)

    statistics_summary.to_csv(
        out_dir / f"summer_permanova_permdisp_{TAXONOMIC_LEVEL}.tsv",
        sep="\t",
        index=False
    )

    print("\nStatistical summary across sites:")
    print(statistics_summary)

    # ---------------------------------------------------------------
    # - Collects all pairwise PERMANOVA results across sites.
    # - Saves a single pairwise summary table.
    pairwise_summary = pd.DataFrame(all_pairwise_results)

    pairwise_summary.to_csv(
        out_dir / f"pairwise_permanova_permdisp_{TAXONOMIC_LEVEL}.tsv",
        sep="\t",
        index=False
    )

    print("\nPairwise PERMANOVA summary:")
    print(pairwise_summary)


    # Summarize raw sample-pair distances into one row per
    # site and between-summer pairing.
    summer_pair_summary = (
        summarize_bray_curtis_by_summer_pair(
            combined_bray_curtis_pairs
        )
    )

    summer_pair_summary.to_csv(
        out_dir /
        f"Fig_02_B_summer_pair_summary_"
        f"{TAXONOMIC_LEVEL}.tsv",
        sep="\t",
        index=False
    )

    # Compare the four S26-Historical summer-pair medians with the
    # six Historical-Historical summer-pair medians within each site.
    panel_b_statistics = test_panel_b_mann_whitney(
        summer_pair_summary
    )

    # Format on write only. This table is delivered as a supplemental
    # table, and full float precision both reads as unpolished and
    # exposes floating-point noise (an r of exactly 1/12 prints as
    # 0.08333333333333326). The in-memory values stay full precision.
    #
    # U is a count of head-to-head comparisons, so it is written as an
    # integer. P-values carry four decimals because three would round
    # the smallest achievable raw p at this sample size (1/210, or
    # 0.0048) in a way that obscures how small it is.
    panel_b_output = panel_b_statistics.copy()

    panel_b_output["Mann_Whitney_U"] = (
        panel_b_output["Mann_Whitney_U"].astype(int)
    )

    for column in (
        "S26_Historical_median",
        "Historical_Historical_median",
        "median_difference",
        "rank_biserial_r",
    ):
        panel_b_output[column] = (
            panel_b_output[column].map("{:.3f}".format)
        )

    for column in (
        "p_value_raw",
        "p_value_Holm",
    ):
        panel_b_output[column] = (
            panel_b_output[column].map("{:.4f}".format)
        )

    panel_b_output.to_csv(
        out_dir /
        f"Fig_02_B_mann_whitney_"
        f"{TAXONOMIC_LEVEL}.tsv",
        sep="\t",
        index=False
    )

    print("\nPanel B Mann-Whitney summary:")
    print(panel_b_statistics)

    # Save standalone Panel A.
    plot_figure_4_panel_a(
        nmds_data=combined_nmds_results,
        statistics_summary=statistics_summary,
        output_path=(
            out_dir /
            f"Fig_02_A_{TAXONOMIC_LEVEL}.png"
        )
    )

    # Save standalone Panel B.
    plot_figure_4_panel_b(
        summer_pair_summary=summer_pair_summary,
        panel_b_statistics=panel_b_statistics,
        output_path=(
            out_dir /
            f"Fig_02_B_{TAXONOMIC_LEVEL}.png"
        )
    )

    # Save combined Figure 4.
    plot_combined_figure_4(
        nmds_data=combined_nmds_results,
        summer_pair_summary=summer_pair_summary,
        statistics_summary=statistics_summary,
        panel_b_statistics=panel_b_statistics,
        output_path=(
            out_dir /
            f"Fig_02_A_B_combined_{TAXONOMIC_LEVEL}.png"
        )
    )







if __name__ == "__main__":
    main()
