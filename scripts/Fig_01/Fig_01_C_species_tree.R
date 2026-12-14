#!/usr/bin/env Rscript
# Fig_01_C_species_tree.R
# ======================
# Panel C of Figure 1: a metacoder "heat tree" of the viral taxonomy detected
# across all Texas samples.
#
# Inputs (from Fig_01_C_prep.py):
#   output/Fig_01_C_taxonomy_abundance.tsv  -- species lineages (builds the tree topology)
#   output/Fig_01_C_node_stats.tsv          -- per-node TRUE-unique prevalence + richness
# Output:
#   output/Fig_01_C_heat_tree_<level>.png
#
# Encoding:
#   node size  = prevalence  (# unique samples the clade was detected in)
#   node color = World Cup abundance (summed RPKMF over samples collected during
#                the World Cup window; the full Texas topology is kept as context,
#                with the WC signal highlighted by color)
#
# NOTE: the Prevalence key's number breaks are hardcoded; may want round(seq(...)) if running on new data.
# ---------------------------------------------------------------------------
# GLOBAL KNOB: how deep to draw the tree. 1,333 species is an unreadable
# hairball, so we prune to a rank. Change TAXA_LEVEL here, or pass it as the
# first CLI arg (a rank name like "genus", or a depth number 0-6).
TAXA_LEVEL <- "family"
# ---------------------------------------------------------------------------

suppressMessages({
  library(metacoder)
  library(ggplot2)
  library(scales)   # col_numeric(): map abundances onto the detected-color gradient
})

# Color for clades NOT detected during the World Cup (abundance == 0). Kept
# visually distinct from the gradient's low end so "absent" reads differently
# from "present but rare". NOTE: metacoder's default gradient starts at grey,
# so the detected gradient below deliberately excludes grey.
NOT_DETECTED_COL <- "grey80"
DETECTED_PALETTE <- c("#BBDF27FF", "#85D44AFF", "#54C568FF", "#2FB47CFF",
                      "#1FA188FF", "#228C8DFF", "#2A788EFF")

# How to space the abundance color scale:
#   "sqrt"   = square-root ruler (metacoder's default; gives small clades more
#              color, keeps the high end from dominating). Matches the original figure.
#   "linear" = equal abundance -> equal color (high-abundance clades dominate).
COLOR_TRANS <- "sqrt"
trans_fun <- if (COLOR_TRANS == "sqrt") sqrt else identity  # applied to node values

RANKS <- c("kingdom", "phylum", "class", "order", "family", "genus", "species")

# Resolve TAXA_LEVEL (CLI overrides the constant above; accepts name or number).
args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1) TAXA_LEVEL <- args[1]
if (grepl("^[0-9]+$", TAXA_LEVEL)) {
  DEPTH <- as.integer(TAXA_LEVEL)
  RANK_NAME <- RANKS[DEPTH + 1]
} else {
  RANK_NAME <- TAXA_LEVEL
  DEPTH <- match(RANK_NAME, RANKS) - 1L
}
stopifnot(!is.na(DEPTH), DEPTH >= 0, DEPTH <= 6)

here <- dirname(sub("--file=", "", commandArgs(trailingOnly = FALSE)[grep("--file=", commandArgs(trailingOnly = FALSE))]))
if (length(here) == 0 || here == "") here <- "."
out_dir <- file.path(here, "output")

tax        <- read.delim(file.path(out_dir, "Fig_01_C_taxonomy_abundance.tsv"), sep = "\t", stringsAsFactors = FALSE)
node_stats <- read.delim(file.path(out_dir, "Fig_01_C_node_stats.tsv"),         sep = "\t", stringsAsFactors = FALSE)

# Build the taxonomy tree from the species lineage strings, then prune to level.
obj   <- parse_tax_data(tax, class_cols = "lineage", class_sep = ";")
obj_f <- filter_taxa(obj, n_supertaxa <= DEPTH)

# Reconstruct each remaining taxon's full lineage path ("Viruses;...;<taxon>")
# so we can attach the TRUE-unique prevalence/richness computed in Python.
# supertaxa(...) returns each taxon followed by its ancestors up to the root;
# reversing gives root-first, matching node_stats$path.
lineages <- supertaxa(obj_f, recursive = TRUE, include_input = TRUE, value = "taxon_names")
path_str <- vapply(lineages, function(x) paste(rev(x), collapse = ";"), character(1))

idx <- match(path_str, node_stats$path)
if (anyNA(idx)) stop("Unmatched taxa paths: ", sum(is.na(idx)),
                     " (e.g. ", path_str[which(is.na(idx))[1]], ")")
node_prevalence <- node_stats$n_samples[idx]   # size
node_wc_abund   <- node_stats$wc_RPKMF[idx]    # color: World Cup abundance (RPKMF)

message("taxa drawn: ", length(taxon_names(obj_f)), "  (pruned to <= ", RANK_NAME, ")",
        "  max prevalence = ", max(node_prevalence))

set.seed(1)  # reproducible layout
out_png <- file.path(out_dir, paste0("Fig_01_C_heat_tree_", RANK_NAME, ".png"))

# Label only the terminal (leaf) nodes -- taxa with no subtaxa after pruning.
# Everything higher in the tree is left blank to reduce clutter.
leaf_labels <- ifelse(n_subtaxa(obj_f) == 0, taxon_names(obj_f), "")

# Build node colors ourselves so "not detected" (abundance 0) gets its own flat
# grey, clearly separated from the gradient used for detected clades. metacoder
# only auto-builds a color legend for NUMERIC node_color, so once we hand it raw
# colors we re-add the legend by hand further below.
# col_numeric maps colors LINEARLY over its domain, so we apply COLOR_TRANS to the
# values ourselves (e.g. sqrt) to reproduce metacoder's square-root color spacing.
detected     <- node_wc_abund > 0
pal          <- col_numeric(DETECTED_PALETTE, domain = range(trans_fun(node_wc_abund[detected])))
node_colors  <- rep(NOT_DETECTED_COL, length(node_wc_abund))
node_colors[detected] <- pal(trans_fun(node_wc_abund[detected]))

p <- heat_tree(
  obj_f,
  node_label = leaf_labels,
  node_size  = node_prevalence,   # prevalence: # samples detected in
  node_color = node_colors,       # grey = not detected during WC; gradient = detected
  node_size_axis_label  = "Prevalence",
  node_size_range = c(0.008, 0.04),
  node_label_size_range = c(0.02, 0.025),
  make_node_legend = FALSE,    # <- we supply raw colors, so add legend by hand
  make_edge_legend = FALSE,
  layout = "davidson-harel",
  initial_layout = "reingold-tilford"
)

# Re-add the legend removed above: a continuous colorbar for detected abundance
# plus a single grey swatch for "not detected". The two invisible geom_points
# exist only to spawn the two legend guides (color = gradient, fill = swatch).
# Under sqrt spacing, default round-number breaks (1e5, 2e5, 3e5) all crowd the top
# of the bar. Pick breaks evenly spaced in sqrt space so labels spread down the bar;
# linear mode keeps ggplot's default round-number ticks (NULL = automatic).
color_breaks <- if (COLOR_TRANS == "sqrt") {
  seq(0, sqrt(max(node_wc_abund)), length.out = 6)^2
} else {
  waiver()
}

p <- p +
  geom_point(data = data.frame(x = NA, y = NA, z = range(node_wc_abund[detected])),
             aes(x, y, color = z), inherit.aes = FALSE) +
  # trans matches the node coloring above so labels (raw RPKMF) sit at the right spots.
  scale_color_gradientn(colors = DETECTED_PALETTE,
                        trans = if (COLOR_TRANS == "sqrt") "sqrt" else "identity",
                        breaks = color_breaks,
                        labels = scales::label_number(scale_cut = scales::cut_short_scale()),
                        name = "Abundance (RPKMF)") +
  geom_point(data = data.frame(x = NA, y = NA, g = "Not detected"),
             aes(x, y, fill = g), inherit.aes = FALSE, shape = 21, color = NA) +
  scale_fill_manual(name = NULL, values = c("Not detected" = NOT_DETECTED_COL)) +
  # Prevalence (node size) legend: turning off metacoder's node legend above also
  # dropped its size key, so re-add one. scale_size_area matches metacoder's "area"
  # size scaling (value 0 -> size 0). Legend circle sizes are representative, not a
  # pixel-exact match to the tree nodes.
  geom_point(data = data.frame(x = NA, y = NA, s = range(node_prevalence)),
             aes(x, y, size = s), inherit.aes = FALSE) +
  scale_size_area(name = "Prevalence", max_size = 22,
                  breaks = c(1000, 3000, 5000)) +
  guides(color = guide_colorbar(order = 1, barheight = unit(5, "cm"),  # taller bar = more room between value labels
                                title.vjust = 2),                       # nudge "Abundance (RPKMF)" title up
         size  = guide_legend(order = 2),
         fill  = guide_legend(order = 3, override.aes = list(size = 6)))  # bump grey "Not detected" dot

# White background + padding so edge labels aren't clipped.
# Legend text is enlarged to sit visually with the tree's taxon labels; metacoder's
# own legend scales text to the plot (~0.11 length for title, ~0.09 for labels), so
# we mirror that ~1.2x title:label ratio here in fixed points (LEGEND_TEXT knob).
LEGEND_TEXT <- 18   # base legend label size (pt); title = 1.2x this
p <- p +
  theme(plot.background  = element_rect(fill = "white", color = NA),
        panel.background = element_rect(fill = "white", color = NA),
        plot.margin = margin(20, 20, 20, 20),
        legend.title = element_text(size = LEGEND_TEXT * 1.2),
        legend.text  = element_text(size = LEGEND_TEXT))

ggsave(out_png, plot = p, width = 15, height = 11, dpi = 300, bg = "white")
message("  saved -> ", out_png)
