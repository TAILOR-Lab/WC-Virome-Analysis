"""
filter_human_viruses.py
=======================
Make human-infecting and human-pathogenic versions of the full table (reviewer comment). "All viruses"
is the unfiltered table, so it is not copied.

Stage 1 -- candidate list (run without --manual)
  Species that are plausibly human-infecting:
    1. Virus-Host DB lists a human host (host taxid 9606) for the species name (lineage or virus name).
    2. ICTV veto: drop species ICTV lists as non-vertebrate only (`Host source`, compared per category
       because "invertebrates" contains "vertebrates"). Species absent from ICTV are not vetoed.
    3. Name cue: add species whose name contains human|homin|homo|homsa|humas, unless vetoed or the
       name contains an animal word.
  Writes results/human_filter/human_filter_candidates.tsv. Neither database records pathogenicity, so
  the candidates are then curated BY HAND: fill in `Human-infecting` and `Human-pathogen` (TRUE/FALSE).

Stage 2 -- filter the full table (run with --manual <curated file>)
  Keeps every row (all subspecies) of the species marked TRUE. Writes, next to the all-viruses table in data/output/:
    <table>_human_infecting.tsv    <table>_human_pathogen.tsv
  and counts to results/human_filter/human_filter_tiers_summary.txt. Run once; re-run after editing the curated file.

Inputs: data/original/<table>.tsv (full table from pre-processing.py), data/reference/virushostdb_2026-11-06.tsv
        (genome.jp/ftp/db/virushostdb), data/reference/VMR_MSL41.v1.20260729.xlsx (ictv.global/vmr).
The curated file is only read, never written.

Usage:  python scripts/filter_human_viruses.py
        python scripts/filter_human_viruses.py --manual results/human_filter/<curated file>.tsv
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
TABLE = "tax_profiles_combined_dereplicated_with_metadata_standardized"
ANIMAL_RE = re.compile(r"\b(?:avian|bird|chicken|duck|goose|turkey|swine|porcine|pig|bovine|cow|cattle|ovine|sheep|caprine|goat|equine|"
                       r"horse|canine|dog|feline|cat|murine|mouse|rat|rodent|bat|simian|monkey|macaque|rhesus|camel|rabbit|deer|ferret|"
                       r"mink|raccoon|tiger|bactrian|primate|ape|chimpanzee|rattus|fowl)\b", re.I)
NAME_CUE_RE = re.compile(r"human|homin|homo|homsa|humas", re.I)


def stage1_candidates(df, vhdb, vmr):
    """Species-level table of candidates (steps 1-3)."""
    sp = (df.dropna(subset=["species"]).assign(_k=lambda d: d.species.str.replace("^s__", "", regex=True).str.strip())
          .groupby("_k").agg(family=("family", "first"), genus=("genus", "first"), n_rows=("species", "size"),
                             n_samples=("sample_ID", "nunique"), total_RPKMF=("RPKMF", "sum")).reset_index()
          .rename(columns={"_k": "species"}))
    sp["family"] = sp.family.fillna("").str.replace("^f__", "", regex=True)
    sp["genus"] = sp.genus.fillna("").str.replace("^g__", "", regex=True)
    key = sp.species.str.lower()

    ictv = defaultdict(set)  # ICTV species -> host categories
    for n, h in zip(vmr["Species"].fillna("").str.strip().str.lower(), vmr["Host source"].fillna("")):
        ictv[n] |= {p.replace("(S)", "").strip() for p in h.split(",") if p.replace("(S)", "").strip()}
    keys, human, alias = set(key), set(), defaultdict(set)
    for lin, name, taxid in zip(vhdb["virus lineage"].fillna(""), vhdb["virus name"].fillna(""), vhdb["host tax id"].fillna("")):
        toks = {x.strip().lower() for x in lin.split(";") if x.strip()} | {name.strip().lower()}
        if taxid == "9606":
            human |= toks
        for k in toks & keys:               # old dataset names -> ICTV names that share a lineage row
            alias[k] |= toks & set(ictv)

    def vetoed(k):
        names = ({k} & set(ictv)) | alias.get(k, set())
        return bool(names) and "vertebrates" not in set().union(*[ictv[n] for n in names])

    step1, veto = key.isin(human), key.map(vetoed)
    cue = sp.species.str.contains(NAME_CUE_RE) & ~sp.species.str.contains(ANIMAL_RE)
    sp["kept_by_step"] = (step1 & ~veto).map({True: "1 Virus-Host DB human"}).fillna((cue & ~veto).map({True: "3 name cue"}))
    return sp.dropna(subset=["kept_by_step"]).sort_values("total_RPKMF", ascending=False)


def flag(s, col):
    s = s.astype(str).str.strip().str.upper()
    if (~s.isin(["TRUE", "FALSE"])).any():
        raise SystemExit(f"{col}: blank or non-TRUE/FALSE cells in rows {list(s.index[~s.isin(['TRUE', 'FALSE'])][:5])}")
    return s.eq("TRUE")


def stage2_tiers(df, manual_path, out):
    man = pd.read_csv(manual_path, sep="\t", dtype=str)
    man["species"] = man.species.str.strip()
    man["infecting"], man["pathogen"] = flag(man["Human-infecting"], "Human-infecting"), flag(man["Human-pathogen"], "Human-pathogen")
    if man.species.duplicated().any() or (man.pathogen & ~man.infecting).any():
        raise SystemExit("curated file has duplicate species, or pathogen TRUE with infecting FALSE")
    key = df.species.fillna("").str.replace("^s__", "", regex=True).str.strip()
    if set(man.species) - set(key):
        raise SystemExit(f"species not in the table: {sorted(set(man.species) - set(key))[:5]}")
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"curated file: {manual_path}"]
    for name, col in [("human_infecting", "infecting"), ("human_pathogen", "pathogen")]:
        d = df[key.isin(set(man.loc[man[col], "species"]))]
        d.to_csv(out / f"{TABLE}_{name}.tsv", sep="\t", index=False)
        lines.append(f"{name:16s} species {key[d.index].nunique():4d} | rows {len(d):8,d} | samples {d.sample_ID.nunique():5,d} | RPKMF {100 * d.RPKMF.sum() / df.RPKMF.sum():.2f}%")
    (PROJECT / "results" / "human_filter" / "human_filter_tiers_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manual", help="curated species file -> run stage 2")
    ap.add_argument("--table", default=PROJECT / "data" / "original" / f"{TABLE}.tsv")
    ap.add_argument("--vhdb", default=PROJECT / "data" / "reference" / "virushostdb_2026-11-06.tsv")
    ap.add_argument("--vmr", default=PROJECT / "data" / "reference" / "VMR_MSL41.v1.20260729.xlsx")
    ap.add_argument("--out-dir", default=PROJECT / "results" / "human_filter")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.table, sep="\t", low_memory=False)
    if a.manual:
        stage2_tiers(df, a.manual, PROJECT / "data" / "output")
    else:
        vmr = pd.read_excel(a.vmr, sheet_name=next(s for s in pd.ExcelFile(a.vmr).sheet_names if s.upper().startswith("VMR")), dtype=str)
        c = stage1_candidates(df, pd.read_csv(a.vhdb, sep="\t", dtype=str), vmr)
        c.to_csv(out / "human_filter_candidates.tsv", sep="\t", index=False)
        print(f"{len(c)} candidate species ({100 * c.total_RPKMF.sum() / df.RPKMF.sum():.2f}% of RPKMF) -> {out / 'human_filter_candidates.tsv'}")


if __name__ == "__main__":
    main()
