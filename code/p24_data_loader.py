#!/usr/bin/env python3
"""
Deterministic data loader & harmonizer for Article 70.
Harmonizes:
  1. WHO Mortality Database (ICD-10 List 103/104 1994-2024 + ICD-9 BTL 1979-2013 + mort_pop)
  2. World Bank UN-WPP 5-year age-sex population (1975-2024) + macroeconomic indicators
  3. IARC CI5plus Summary (1953-2017, strictly <=2017 ceiling, ethnic_code==99, non-overlapping constant-registry panels)
  4. IARC GLOBOCAN v3/2024 cross-sectional anchor (185 countries)
  5. WHO GHO OData (Obesity NCD_BMI_30A, Diabetes NCD_GLUC_04, Alcohol SA_0000001688, Smoking M_Est_smk_curr_std, Imaging DEVICES08/09/23)
  6. OECD Health Statistics SDMX Medical Technology (CT_SCAN, MRI, MAMM per million, 1980-2025)
"""
from __future__ import annotations

import gzip
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"

# -----------------------------------------------------------------------------
# 1. Segi-Doll World Standard Population Weights (1960/1966; Bray & Ferlay 2014)
# -----------------------------------------------------------------------------
# Age bands: 0..11 correspond to 5-year bands 20-24 (idx 0) through 75-79 (idx 11), plus 80-84 (idx 12)
AGE_BANDS_12 = [
    "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
    "50-54", "55-59", "60-64", "65-69", "70-74", "75-79",
]
AGE_BANDS_13 = AGE_BANDS_12 + ["80-84"]
WHO_DEATH_COLS_13 = [f"Deaths{i}" for i in range(10, 23)]  # Deaths10=20-24 .. Deaths22=80-84
WHO_POP_COLS_13 = [f"Pop{i}" for i in range(10, 23)]       # Pop10=20-24 .. Pop22=80-84
WB_AGE_CODES_12 = [
    "2024", "2529", "3034", "3539", "4044", "4549",
    "5054", "5559", "6064", "6569", "7074", "7579",
]

# Segi-Doll raw weights (out of 100,000 total standard pop):
# 20-24: 8000, 25-29: 8000, 30-34: 6000, 35-39: 6000, 40-44: 6000, 45-49: 6000  (sum = 40,000)
# 50-54: 5000, 55-59: 4000, 60-64: 4000, 65-69: 3000, 70-74: 2000, 75-79: 1000  (sum = 19,000)
# 80-84:  500                                                                   (sum 50-84 = 19,500)
SEGI_RAW_EARLY_20_49 = np.array([8.0, 8.0, 6.0, 6.0, 6.0, 6.0], dtype=float)
SEGI_W_EARLY_20_49 = SEGI_RAW_EARLY_20_49 / SEGI_RAW_EARLY_20_49.sum()

SEGI_RAW_EARLY_25_49 = np.array([8.0, 6.0, 6.0, 6.0, 6.0], dtype=float)
SEGI_W_EARLY_25_49 = SEGI_RAW_EARLY_25_49 / SEGI_RAW_EARLY_25_49.sum()

SEGI_RAW_LATE_50_79 = np.array([5.0, 4.0, 4.0, 3.0, 2.0, 1.0], dtype=float)
SEGI_W_LATE_50_79 = SEGI_RAW_LATE_50_79 / SEGI_RAW_LATE_50_79.sum()

SEGI_RAW_LATE_50_84 = np.array([5.0, 4.0, 4.0, 3.0, 2.0, 1.0, 0.5], dtype=float)
SEGI_W_LATE_50_84 = SEGI_RAW_LATE_50_84 / SEGI_RAW_LATE_50_84.sum()

# WHO 2000-2025 World Standard Population weights (for multiverse sensitivity!)
WHO2000_RAW_EARLY = np.array([8.22, 7.93, 7.61, 7.15, 6.59, 6.04], dtype=float)
WHO2000_W_EARLY = WHO2000_RAW_EARLY / WHO2000_RAW_EARLY.sum()
WHO2000_RAW_LATE = np.array([5.37, 4.55, 3.72, 2.96, 2.21, 1.52], dtype=float)
WHO2000_W_LATE = WHO2000_RAW_LATE / WHO2000_RAW_LATE.sum()


# -----------------------------------------------------------------------------
# 2. Harmonized 24-Site Pan-Cancer Ontology (23 Non-Breast + Female Breast Anchor)
# -----------------------------------------------------------------------------
# Exact 1:1 alignment across WHO ICD-10 (3-char prefix), IARC CI5plus cancer_code, and WHO ICD-9 BTL (where exact 1:1 exists)
CANCER_SITES: List[Dict] = [
    {"id": "Colorectum", "label": "Colorectum", "icd10": ["C18", "C19", "C20", "C21"], "ci5": [5, 6], "sex": "both", "btl9": ["B093", "B094"], "group": "Digestive/Metabolic"},
    {"id": "Pancreas", "label": "Pancreas", "icd10": ["C25"], "ci5": [9], "sex": "both", "btl9": ["B096"], "group": "Digestive/Metabolic"},
    {"id": "Corpus_uteri", "label": "Corpus uteri", "icd10": ["C54"], "ci5": [17], "sex": "female", "btl9": ["B122"], "group": "Hormonal/Metabolic"},
    {"id": "Liver", "label": "Liver & bile ducts", "icd10": ["C22"], "ci5": [7], "sex": "both", "btl9": ["B095"], "group": "Digestive/Metabolic"},
    {"id": "Gallbladder", "label": "Gallbladder & biliary", "icd10": ["C23", "C24"], "ci5": [8], "sex": "both", "btl9": [], "group": "Digestive/Metabolic"},
    {"id": "Thyroid", "label": "Thyroid", "icd10": ["C73"], "ci5": [25], "sex": "both", "btl9": [], "group": "Screening/Imaging"},
    {"id": "Kidney", "label": "Kidney & renal pelvis", "icd10": ["C64", "C65"], "ci5": [21], "sex": "both", "btl9": [], "group": "Screening/Imaging"},
    {"id": "Prostate", "label": "Prostate", "icd10": ["C61"], "ci5": [19], "sex": "male", "btl9": ["B124"], "group": "Screening/Imaging"},
    {"id": "Melanoma", "label": "Melanoma of skin", "icd10": ["C43"], "ci5": [13], "sex": "both", "btl9": ["B111"], "group": "Screening/Imaging"},
    {"id": "Testis", "label": "Testis", "icd10": ["C62"], "ci5": [20], "sex": "male", "btl9": [], "group": "Genitourinary"},
    {"id": "Breast", "label": "Breast (female)", "icd10": ["C50"], "ci5": [15], "sex": "female", "btl9": ["B113"], "group": "Hormonal/Breast"},
    {"id": "Ovary", "label": "Ovary", "icd10": ["C56"], "ci5": [18], "sex": "female", "btl9": ["B123"], "group": "Hormonal/Gynecologic"},
    {"id": "NHL", "label": "Non-Hodgkin lymphoma", "icd10": ["C82", "C83", "C84", "C85", "C86", "C96"], "ci5": [27], "sex": "both", "btl9": [], "group": "Hematologic"},
    {"id": "Hodgkin", "label": "Hodgkin lymphoma", "icd10": ["C81"], "ci5": [26], "sex": "both", "btl9": [], "group": "Hematologic"},
    {"id": "Myeloma", "label": "Multiple myeloma", "icd10": ["C88", "C90"], "ci5": [28], "sex": "both", "btl9": [], "group": "Hematologic"},
    {"id": "Leukaemia", "label": "Leukaemia", "icd10": ["C91", "C92", "C93", "C94", "C95"], "ci5": [29], "sex": "both", "btl9": ["B141"], "group": "Hematologic"},
    {"id": "Lung", "label": "Lung & trachea", "icd10": ["C33", "C34"], "ci5": [11], "sex": "both", "btl9": ["B101"], "group": "Tobacco/Infection"},
    {"id": "Larynx", "label": "Larynx", "icd10": ["C32"], "ci5": [10], "sex": "both", "btl9": ["B100"], "group": "Tobacco/Infection"},
    {"id": "Stomach", "label": "Stomach", "icd10": ["C16"], "ci5": [4], "sex": "both", "btl9": ["B091"], "group": "Tobacco/Infection"},
    {"id": "Oesophagus", "label": "Oesophagus", "icd10": ["C15"], "ci5": [3], "sex": "both", "btl9": ["B090"], "group": "Tobacco/Infection"},
    {"id": "Cervix", "label": "Cervix uteri", "icd10": ["C53"], "ci5": [16], "sex": "female", "btl9": ["B120"], "group": "Tobacco/Infection"},
    {"id": "Bladder", "label": "Bladder", "icd10": ["C67"], "ci5": [22], "sex": "both", "btl9": ["B126"], "group": "Tobacco/Infection"},
    {"id": "Oral_pharynx", "label": "Lip, oral cavity & pharynx", "icd10": [f"C{i:02d}" for i in range(0, 15)], "ci5": [2], "sex": "both", "btl9": ["B08"], "group": "Tobacco/Infection"},
    {"id": "Brain_CNS", "label": "Brain & CNS", "icd10": ["C70", "C71", "C72"], "ci5": [24], "sex": "both", "btl9": [], "group": "Negative Control"},
]

ICD10_TO_SITE: Dict[str, str] = {}
CI5_TO_SITE: Dict[int, str] = {}
BTL9_TO_SITE: Dict[str, str] = {}
SITE_META: Dict[str, Dict] = {}
for s in CANCER_SITES:
    SITE_META[s["id"]] = s
    for code in s["icd10"]:
        ICD10_TO_SITE[code] = s["id"]
    for cid in s["ci5"]:
        CI5_TO_SITE[cid] = s["id"]
    for bcode in s["btl9"]:
        BTL9_TO_SITE[bcode] = s["id"]

# Exclude subnational UK components from WHO Mortality national panel (4308 is United Kingdom total)
WHO_EXCLUDE_SUBNATIONAL = {4310, 4320, 4330, 4086, 4087, 4088}  # UK components + historical East/West Germany

# Explicit deterministic WHO country code -> ISO3 table for ALL major WHO Mortality countries
WHO_NAME_TO_ISO3_OVERRIDES = {
    "united states of america": "USA",
    "united kingdom": "GBR",
    "republic of korea": "KOR",
    "czech republic": "CZE",
    "hong kong sar": "HKG",
    "russian federation": "RUS",
    "republic of moldova": "MDA",
    "venezuela": "VEN",
    "slovakia": "SVK",
    "kyrgyzstan": "KGZ",
    "egypt": "EGY",
    "turkey": "TUR",
    "türkiye": "TUR",
    "bahamas": "BHS",
    "iran (islamic republic of)": "IRN",
    "brunei darussalam": "BRN",
    "north macedonia": "MKD",
    "saint lucia": "LCA",
    "saint vincent and grenadines": "VCT",
    "saint kitts and nevis": "KNA",
    "virgin islands (usa)": "VIR",
    "puerto rico": "PRI",
    "trinidad and tobago": "TTO",
    "dominican republic": "DOM",
    "el salvador": "SLV",
    "costa rica": "CRI",
    "new zealand": "NZL",
    "south africa": "ZAF",
    "netherlands": "NLD",
    "the netherlands": "NLD",
    "bosnia and herzegovina": "BIH",
    "united arab emirates": "ARE",
    "saudi arabia": "SAU",
    "occupied palestinian territory": "PSE",
    "syrian arab republic": "SYR",
    "republic of belarus": "BLR",
    "belarus": "BLR",
    "bolivia": "BOL",
    "cabo verde": "CPV",
    "cape verde": "CPV",
    "china: province of taiwan only": "TWN",
    "macao": "MAC",
    "reunion": "REU",
    "martinique": "MTQ",
    "guadeloupe": "GLP",
    "french guiana": "GUF",
}


def build_country_crosswalk() -> Tuple[pd.DataFrame, Dict[int, str], Dict[int, str]]:
    """Build unified Country Crosswalk linking WHO Country Code <-> ISO3 <-> UN M49 <-> Region/Income/HDI."""
    with gzip.open(RAW_DIR / "iarc_globocan/globocan_populations.json.gz", "rt") as f:
        gpops = json.load(f)
    m49_to_iso3: Dict[int, str] = {}
    iso3_meta: Dict[str, Dict] = {}
    name_to_iso3: Dict[str, str] = {}
    for p in gpops:
        iso3 = str(p.get("country_iso3") or "").strip().upper()
        m49 = p.get("country_code")
        if len(iso3) == 3 and m49 is not None:
            m49_to_iso3[int(m49)] = iso3
            hdi_v = p.get("hdi_value")
            try:
                hdi_f = float(hdi_v) if hdi_v not in (None, "", "NA") else np.nan
            except Exception:
                hdi_f = np.nan
            iso3_meta[iso3] = {
                "iso3": iso3,
                "m49": int(m49),
                "name": str(p.get("label") or "").strip(),
                "who_region": str(p.get("who_region") or "").strip(),
                "hdi_value": hdi_f,
                "hdi_label": str(p.get("hdi_label") or "").strip(),
                "globocan_income": str(p.get("income_label") or "").strip(),
            }
            name_to_iso3[str(p.get("label") or "").strip().lower()] = iso3
            name_to_iso3[str(p.get("short_label") or "").strip().lower()] = iso3

    # Enrich with World Bank official income level & country names (covers HKG, PRI, etc.)
    with gzip.open(RAW_DIR / "worldbank/wb_countries.json.gz", "rt") as f:
        wbc = json.load(f)
    wb_list = wbc[1] if isinstance(wbc, list) and len(wbc) > 1 else wbc
    for c in wb_list:
        iso3 = str(c.get("id") or "").strip().upper()
        if len(iso3) != 3:
            continue
        inc = (c.get("incomeLevel") or {}).get("value", "")
        reg = (c.get("region") or {}).get("value", "")
        cname = str(c.get("name") or "").strip()
        if reg == "Aggregates":
            continue
        name_to_iso3[cname.lower()] = iso3
        if iso3 not in iso3_meta:
            iso3_meta[iso3] = {
                "iso3": iso3, "m49": np.nan, "name": cname,
                "who_region": "", "hdi_value": np.nan, "hdi_label": "", "globocan_income": inc,
            }
        iso3_meta[iso3]["wb_income"] = inc
        iso3_meta[iso3]["wb_region"] = reg
    # Add HKG & PRI WHO regions cleanly
    if "HKG" in iso3_meta and not iso3_meta["HKG"]["who_region"]:
        iso3_meta["HKG"]["who_region"] = "WPRO"
        iso3_meta["HKG"]["m49"] = 344
    if "PRI" in iso3_meta and not iso3_meta["PRI"]["who_region"]:
        iso3_meta["PRI"]["who_region"] = "PAHO"
        iso3_meta["PRI"]["m49"] = 630
    m49_to_iso3[630] = "PRI"
    m49_to_iso3[344] = "HKG"

    # Map WHO Mortality Country codes -> ISO3
    with zipfile.ZipFile(RAW_DIR / "who_mortality/mort_country_codes.zip") as zf:
        who_cc = pd.read_csv(zf.open(zf.namelist()[0]))
    who_to_iso3: Dict[int, str] = {}
    for _, r in who_cc.iterrows():
        cid = int(r["country"])
        if cid in WHO_EXCLUDE_SUBNATIONAL:
            continue
        nm = str(r["name"]).strip()
        nl = nm.lower()
        iso3 = WHO_NAME_TO_ISO3_OVERRIDES.get(nl) or name_to_iso3.get(nl)
        if not iso3:
            # Fuzzy exact start match for clean names
            nl_clean = re.sub(r",.*$", "", nl).strip()
            iso3 = WHO_NAME_TO_ISO3_OVERRIDES.get(nl_clean) or name_to_iso3.get(nl_clean)
        if iso3 and iso3 in iso3_meta:
            who_to_iso3[cid] = iso3
            iso3_meta[iso3]["who_code"] = cid
            iso3_meta[iso3]["who_name"] = nm

    meta_df = pd.DataFrame(list(iso3_meta.values()))
    return meta_df, who_to_iso3, m49_to_iso3


def load_wb_5yr_pop() -> pd.DataFrame:
    """Return DataFrame [iso3, year, sex (1=M,2=F), age_0..age_11 (20-24..75-79), pop_total_sex]."""
    with gzip.open(RAW_DIR / "worldbank/wb_pop_5yr_agesex_1975_2024.json.gz", "rt") as f:
        wbp = json.load(f)
    # Build dicts keyed by (iso3, year)
    tot_m = {(r[0], int(r[1])): float(r[2]) for r in wbp["SP.POP.TOTL.MA.IN"] if r[2] is not None}
    tot_f = {(r[0], int(r[1])): float(r[2]) for r in wbp["SP.POP.TOTL.FE.IN"] if r[2] is not None}
    pct = {}
    for sx_code, sx_int in [("MA", 1), ("FE", 2)]:
        for aidx, ac in enumerate(WB_AGE_CODES_12):
            k = f"SP.POP.{ac}.{sx_code}.5Y"
            for r in wbp.get(k, []):
                if r[2] is not None:
                    pct[(r[0], int(r[1]), sx_int, aidx)] = float(r[2]) / 100.0
    rows = []
    for sx_int, tot_map in [(1, tot_m), (2, tot_f)]:
        for (iso3, yr), tot_val in tot_map.items():
            if len(iso3) != 3 or tot_val <= 0:
                continue
            vals = [pct.get((iso3, yr, sx_int, aidx), np.nan) * tot_val for aidx in range(12)]
            if not any(np.isnan(vals)):
                rec = {"iso3": iso3, "year": yr, "sex": sx_int, "tot_sex": tot_val}
                for aidx in range(12):
                    rec[f"pop_{aidx}"] = vals[aidx]
                rows.append(rec)
    return pd.DataFrame(rows)


def load_who_pop(who_to_iso3: Dict[int, str]) -> pd.DataFrame:
    """Load official WHO mort_pop.zip for Frmat in (0, 1, 2) national rows -> [iso3, year, sex, pop_0..pop_12]."""
    with zipfile.ZipFile(RAW_DIR / "who_mortality/mort_pop.zip") as zf:
        df = pd.read_csv(zf.open(zf.namelist()[0]), low_memory=False)
    df = df[
        df["Admin1"].isna()
        & df["SubDiv"].isna()
        & df["Country"].isin(who_to_iso3.keys())
        & df["Frmat"].isin([0, 1, 2])
        & df["Sex"].isin([1, 2])
    ].copy()
    df["iso3"] = df["Country"].map(who_to_iso3)
    df["year"] = df["Year"].astype(int)
    df["sex"] = df["Sex"].astype(int)
    for idx, col in enumerate(WHO_POP_COLS_13):
        df[f"pop_{idx}"] = pd.to_numeric(df[col], errors="coerce")
    df["tot_sex"] = pd.to_numeric(df["Pop1"], errors="coerce")
    # Deduplicate keeping highest non-null count / Frmat 0 preferred
    df = df.sort_values(["iso3", "year", "sex", "Frmat"]).drop_duplicates(["iso3", "year", "sex"], keep="first")
    keep = ["iso3", "year", "sex", "tot_sex"] + [f"pop_{i}" for i in range(13)]
    df = df[keep].dropna(subset=[f"pop_{i}" for i in range(12)])
    return df


def load_who_mortality_icd10(who_to_iso3: Dict[int, str]) -> pd.DataFrame:
    """Load WHO Mortality ICD-10 (List 103/104, Frmat 0/1/2) aggregated to [iso3, year, sex, site, d_0..d_12]."""
    chunks = []
    usecols = ["Country", "Admin1", "SubDiv", "Year", "List", "Frmat", "Sex", "Cause"] + WHO_DEATH_COLS_13
    for i in range(1, 7):
        with zipfile.ZipFile(RAW_DIR / f"who_mortality/morticd10_part{i}.zip") as zf:
            df = pd.read_csv(zf.open(zf.namelist()[0]), usecols=usecols, low_memory=False)
        df = df[
            df["Admin1"].isna()
            & df["SubDiv"].isna()
            & df["Country"].isin(who_to_iso3.keys())
            & df["List"].astype(str).isin(["103", "104"])
            & df["Frmat"].isin([0, 1, 2])
            & df["Sex"].isin([1, 2])
        ].copy()
        c3 = df["Cause"].astype(str).str.strip().str[:3]
        df["site"] = c3.map(ICD10_TO_SITE)
        df = df[df["site"].notna()].copy()
        if len(df) == 0:
            continue
        df["iso3"] = df["Country"].map(who_to_iso3)
        df["year"] = df["Year"].astype(int)
        df["sex"] = df["Sex"].astype(int)
        for idx, col in enumerate(WHO_DEATH_COLS_13):
            df[f"d_{idx}"] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        # If a country-year somehow appears in both List 103 and 104 (rare), prefer List 104
        df["list_prio"] = (df["List"].astype(str) == "104").astype(int)
        # Aggregate within (iso3, year, sex, site, list_prio)
        dcols = [f"d_{idx}" for idx in range(13)]
        g = df.groupby(["iso3", "year", "sex", "site", "list_prio"], as_index=False)[dcols].sum()
        chunks.append(g)
    full = pd.concat(chunks, ignore_index=True)
    # Sum across parts first for identical (iso3, year, sex, site, list_prio), then keep highest list_prio per (iso3, year)
    dcols = [f"d_{idx}" for idx in range(13)]
    full = full.groupby(["iso3", "year", "sex", "site", "list_prio"], as_index=False)[dcols].sum()
    max_lp = full.groupby(["iso3", "year"])["list_prio"].transform("max")
    full = full[full["list_prio"] == max_lp].drop(columns=["list_prio"]).reset_index(drop=True)
    return full


def load_who_mortality_icd10_coding_audit(who_to_iso3: Dict[int, str]) -> pd.DataFrame:
    """
    Load exact WHO ICD-10 coding-specificity sensitivity series directly from official archives:
      - Uterus_C54_C55 (C54 + C55 combined, female only) + raw C54_only & C55_only for reallocation ratio audit
      - Colorectum_C18_C20 (C18-C20 strictly excluding C21 anus, both sexes)
    """
    chunks = []
    usecols = ["Country", "Admin1", "SubDiv", "Year", "List", "Frmat", "Sex", "Cause"] + WHO_DEATH_COLS_13
    target_c3 = {"C54", "C55", "C18", "C19", "C20"}
    for i in range(1, 7):
        with zipfile.ZipFile(RAW_DIR / f"who_mortality/morticd10_part{i}.zip") as zf:
            df = pd.read_csv(zf.open(zf.namelist()[0]), usecols=usecols, low_memory=False)
        df = df[
            df["Admin1"].isna()
            & df["SubDiv"].isna()
            & df["Country"].isin(who_to_iso3.keys())
            & df["List"].astype(str).isin(["103", "104"])
            & df["Frmat"].isin([0, 1, 2])
            & df["Sex"].isin([1, 2])
        ].copy()
        df["c3"] = df["Cause"].astype(str).str.strip().str[:3]
        df = df[df["c3"].isin(target_c3)].copy()
        if len(df) == 0:
            continue
        df["iso3"] = df["Country"].map(who_to_iso3)
        df["year"] = df["Year"].astype(int)
        df["sex"] = df["Sex"].astype(int)
        for idx, col in enumerate(WHO_DEATH_COLS_13):
            df[f"d_{idx}"] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        df["list_prio"] = (df["List"].astype(str) == "104").astype(int)
        dcols = [f"d_{idx}" for idx in range(13)]
        chunks.append(df.groupby(["iso3", "year", "sex", "c3", "list_prio"], as_index=False)[dcols].sum())
    full = pd.concat(chunks, ignore_index=True)
    dcols = [f"d_{idx}" for idx in range(13)]
    full = full.groupby(["iso3", "year", "sex", "c3", "list_prio"], as_index=False)[dcols].sum()
    max_lp = full.groupby(["iso3", "year"])["list_prio"].transform("max")
    full = full[full["list_prio"] == max_lp].drop(columns=["list_prio"]).reset_index(drop=True)
    # Build audit sites: Uterus_C54_C55 (sex=2), Uterus_C54_raw (sex=2), Uterus_C55_raw (sex=2), Colorectum_C18_C20 (both)
    ut_comb = full[full["c3"].isin(["C54", "C55"]) & (full["sex"] == 2)].groupby(["iso3", "year", "sex"], as_index=False)[dcols].sum()
    ut_comb["site"] = "Uterus_C54_C55"
    ut_c54 = full[(full["c3"] == "C54") & (full["sex"] == 2)].groupby(["iso3", "year", "sex"], as_index=False)[dcols].sum()
    ut_c54["site"] = "Uterus_C54_raw"
    ut_c55 = full[(full["c3"] == "C55") & (full["sex"] == 2)].groupby(["iso3", "year", "sex"], as_index=False)[dcols].sum()
    ut_c55["site"] = "Uterus_C55_raw"
    crc_pure = full[full["c3"].isin(["C18", "C19", "C20"])].groupby(["iso3", "year", "sex"], as_index=False)[dcols].sum()
    crc_pure["site"] = "Colorectum_C18_C20"
    return pd.concat([ut_comb, ut_c54, ut_c55, crc_pure], ignore_index=True)


def load_who_mortality_icd9_btl(who_to_iso3: Dict[int, str]) -> pd.DataFrame:
    """Load WHO Mortality ICD-9 BTL (List 09A/09B, Frmat 0/1/2) for the 14 exact 1:1 BTL-mapped sites (1979-2013)."""
    usecols = ["Country", "Admin1", "SubDiv", "Year", "List", "Frmat", "Sex", "Cause"] + WHO_DEATH_COLS_13
    with zipfile.ZipFile(RAW_DIR / "who_mortality/morticd09.zip") as zf:
        df = pd.read_csv(zf.open(zf.namelist()[0]), usecols=usecols, low_memory=False)
    df = df[
        df["Admin1"].isna()
        & df["SubDiv"].isna()
        & df["Country"].isin(who_to_iso3.keys())
        & df["Frmat"].isin([0, 1, 2])
        & df["Sex"].isin([1, 2])
    ].copy()
    c_str = df["Cause"].astype(str).str.strip()
    df["site"] = c_str.map(BTL9_TO_SITE)
    df = df[df["site"].notna()].copy()
    df["iso3"] = df["Country"].map(who_to_iso3)
    df["year"] = df["Year"].astype(int)
    df["sex"] = df["Sex"].astype(int)
    for idx, col in enumerate(WHO_DEATH_COLS_13):
        df[f"d_{idx}"] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    dcols = [f"d_{idx}" for idx in range(13)]
    return df.groupby(["iso3", "year", "sex", "site"], as_index=False)[dcols].sum()


# Preferred national/non-overlapping registry selection rules for IARC CI5plus (ethnic_code==99)
CI5_NATIONAL_OVERRIDES = {
    "AUT": [4000099],     # National Austria (1998-2017) avoids double-counting Tyrol/Vorarlberg
    "KOR": [41000099],    # National Republic of Korea (1999-2017) avoids double-counting Seoul/Busan/Incheon
    "USA": [84008099],    # USA NPCR 45 States + DC (1998-2017) avoids overlapping SEER-9/LA
}
CI5_EXCLUDE_OVERSEAS = {25009199}  # Exclude Martinique from Metropolitan France when pairing with WHO France


def load_ci5plus_clean(m49_to_iso3: Dict[int, str], mode: str = "modern") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load IARC CI5plus Summary (strictly <= 2017 ceiling!), enforcing:
      - ethnic_code == 99 only (eliminates citizen-only Gulf and US race-stratified subsets)
      - non-overlapping national registry priority in AUT, KOR, USA (mode='modern': NPCR 45 states; mode='long40': SEER-9)
      - excludes overseas Martinique from Metropolitan France
      - constant-registry panel rule: within each country, retains ONLY registries covering 100% of every year in the chosen panel!
    Returns (cases_py_df [iso3, year, sex, site, c_0..c_11, py_0..py_11], registry_meta_df).
    """
    with zipfile.ZipFile(RAW_DIR / "iarc_ci5plus/CI5plus_Summary.zip") as zf:
        idd = pd.read_csv(zf.open("id_dict.csv"))
        dat = pd.read_csv(zf.open("data.csv"), low_memory=False)
    # Strictly enforce 2017 ceiling
    dat = dat[dat["year"] <= 2017].copy()
    idd = idd[(idd["ethnic_code"] == 99) & (~idd["id_code"].isin(CI5_EXCLUDE_OVERSEAS))].copy()
    idd["iso3"] = idd["country_code"].map(m49_to_iso3)
    idd = idd[idd["iso3"].notna()].copy()

    # Determine registry year spans
    spans = dat.groupby("id_code")["year"].agg(ymin="min", ymax="max", nyrs="nunique").reset_index()
    idd = idd.merge(spans, on="id_code", how="inner")

    selected_regs = []
    meta_rows = []
    for iso3, grp in idd.groupby("iso3"):
        if mode == "modern":
            if iso3 in CI5_NATIONAL_OVERRIDES:
                sub = grp[grp["id_code"].isin(CI5_NATIONAL_OVERRIDES[iso3])]
            else:
                # Choose constant-panel disjoint registries that cover up to 2016/2017 for >=15 continuous years
                # Prefer registries starting <= 2003 and ending >= 2016
                cand = grp[(grp["ymin"] <= 2003) & (grp["ymax"] >= 2016)].copy()
                if len(cand) == 0:
                    cand = grp[grp["nyrs"] >= 15].copy()
                sub = cand
        else:  # long40: 1978-2017 40-year cohort panel!
            if iso3 == "USA":
                sub = grp[grp["id_code"] == 84002099]  # USA SEER-9 (1978-2017)
            elif iso3 == "AUT":
                sub = grp[grp["id_code"].isin([4000799])]  # Tyrol (1988-2017)
            else:
                sub = grp[(grp["ymin"] <= 1983) & (grp["ymax"] >= 2016)]
        if len(sub) == 0:
            continue
        # Constant-panel common window across selected registries for this country
        panel_start = int(sub["ymin"].max())
        panel_end = int(sub["ymax"].min())
        if panel_end - panel_start + 1 < 14:
            # Drop the shortest-span late-joining registry and re-evaluate
            best_end = int(sub["ymax"].max())
            sub = sub[sub["ymax"] >= best_end - 1].sort_values("ymin").head(max(1, len(sub) - 1))
            panel_start = int(sub["ymin"].max())
            panel_end = int(sub["ymax"].min())
        if panel_end - panel_start + 1 < 14:
            continue
        for _, rr in sub.iterrows():
            selected_regs.append((iso3, int(rr["id_code"]), panel_start, panel_end))
        meta_rows.append({
            "iso3": iso3,
            "n_registries": len(sub),
            "registry_ids": ",".join(str(int(x)) for x in sub["id_code"].tolist()),
            "registry_labels": "; ".join(sub["id_label"].tolist()),
            "panel_start": panel_start,
            "panel_end": panel_end,
            "panel_years": panel_end - panel_start + 1,
        })

    sel_df = pd.DataFrame(selected_regs, columns=["iso3", "id_code", "panel_start", "panel_end"])
    # Long format: id_code, sex, cancer_code, age (5=20-24 .. 16=75-79, 17=80-84), cases, py, year
    dat = dat[dat["age"].isin(range(5, 18)) & dat["sex"].isin([1, 2])].copy()
    dat = dat.merge(sel_df, on="id_code", how="inner")
    dat = dat[(dat["year"] >= dat["panel_start"]) & (dat["year"] <= dat["panel_end"])].copy()
    dat["aidx"] = dat["age"].astype(int) - 5  # 0=20-24 .. 11=75-79, 12=80-84
    dat["site"] = dat["cancer_code"].map(CI5_TO_SITE)
    dat["cases"] = pd.to_numeric(dat["cases"], errors="coerce").fillna(0.0)
    dat["py"] = pd.to_numeric(dat["py"], errors="coerce").fillna(0.0)

    # IMPORTANT: Deduplicate py per (iso3, id_code, year, sex, aidx) BEFORE summing across disjoint registries
    # so merging Colon (5) + Rectum (6) NEVER double-counts person-years!
    py_by_reg = dat.groupby(["iso3", "id_code", "year", "sex", "aidx"], as_index=False)["py"].max()
    py_country = py_by_reg.groupby(["iso3", "year", "sex", "aidx"], as_index=False)["py"].sum()

    dat_site = dat[dat["site"].notna()].copy()
    c_country = dat_site.groupby(["iso3", "year", "sex", "site", "aidx"], as_index=False)["cases"].sum()
    merged = c_country.merge(py_country, on=["iso3", "year", "sex", "aidx"], how="inner")
    return merged, pd.DataFrame(meta_rows)


def load_gho_oecd_wb_covariates() -> Dict[str, pd.DataFrame]:
    """Load WHO GHO risk factors, WHO GHO imaging devices, OECD CT/MRI per million, and World Bank GDP/HealthExp."""
    out = {}
    # WHO GHO
    gho_files = {
        "obesity": "gho_NCD_BMI_30A.json.gz",
        "diabetes": "gho_NCD_GLUC_04.json.gz",
        "alcohol": "gho_SA_0000001688.json.gz",
        "smoking": "gho_M_Est_smk_curr_std.json.gz",
        "gho_mri": "gho_DEVICES08.json.gz",
        "gho_ct": "gho_DEVICES09.json.gz",
        "gho_mamm": "gho_DEVICES23.json.gz",
    }
    for key, fn in gho_files.items():
        with gzip.open(RAW_DIR / "who_gho" / fn, "rt") as f:
            vals = json.load(f).get("value", [])
        df = pd.DataFrame(vals)
        df = df[df["SpatialDimType"] == "COUNTRY"].copy()
        df["iso3"] = df["SpatialDim"].astype(str).str.upper()
        df["year"] = pd.to_numeric(df["TimeDim"], errors="coerce")
        df["val"] = pd.to_numeric(df["NumericValue"], errors="coerce")
        df = df[df["year"].notna() & df["val"].notna() & (df["year"] <= 2024)].copy()
        df["year"] = df["year"].astype(int)
        if "Dim1" in df.columns and df["Dim1"].notna().any():
            btsx = df[df["Dim1"] == "SEX_BTSX"]
            if len(btsx) > 0:
                df = btsx.copy()
        out[key] = df.groupby(["iso3", "year"], as_index=False)["val"].mean()

    # OECD CT_SCAN, MRI, MAMM per million (10P6HB, _T total provider preferred, fallback HP1)
    oecd = pd.read_csv(RAW_DIR / "oecd_health/oecd_med_tech.csv.gz", low_memory=False)
    oecd = oecd[(oecd["UNIT_MEASURE"] == "10P6HB") & (oecd["MEDICAL_TECH"].isin(["CT_SCAN", "MRI", "MAMM"]))].copy()
    oecd["iso3"] = oecd["REF_AREA"].astype(str).str.upper()
    oecd["year"] = pd.to_numeric(oecd["TIME_PERIOD"], errors="coerce")
    oecd["val"] = pd.to_numeric(oecd["OBS_VALUE"], errors="coerce")
    oecd = oecd[oecd["year"].notna() & oecd["val"].notna()].copy()
    oecd["year"] = oecd["year"].astype(int)
    # Prefer _T (all providers), else HP1 (hospitals), else HP34
    prio = {"_T": 0, "HP1": 1, "HP34": 2}
    oecd["prov_prio"] = oecd["HEALTH_CARE_PROVIDER"].map(prio).fillna(9)
    oecd = oecd.sort_values(["iso3", "MEDICAL_TECH", "year", "prov_prio"]).drop_duplicates(
        ["iso3", "MEDICAL_TECH", "year"], keep="first"
    )
    out["oecd_tech"] = oecd[["iso3", "MEDICAL_TECH", "year", "val"]].reset_index(drop=True)

    # World Bank GDP per capita, Health Exp per capita, Total Population
    for key, fn in [
        ("gdp_pc", "wb_NY.GDP.PCAP.CD.json.gz"),
        ("che_pc", "wb_SH.XPD.CHEX.PC.CD.json.gz"),
        ("tot_pop", "wb_SP.POP.TOTL.json.gz"),
    ]:
        with gzip.open(RAW_DIR / "worldbank" / fn, "rt") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and "data" in raw:
            recs = raw["data"]
        elif isinstance(raw, list) and len(raw) > 1 and isinstance(raw[1], list):
            recs = raw[1]
        else:
            recs = raw
        rows = []
        for r in recs:
            if not isinstance(r, dict):
                continue
            v = r.get("value")
            iso3 = r.get("countryiso3code") or (r.get("country") or {}).get("id", "")
            yr = r.get("date")
            if v is not None and len(str(iso3)) == 3 and str(yr).isdigit():
                rows.append({"iso3": str(iso3).upper(), "year": int(yr), "val": float(v)})
        out[key] = pd.DataFrame(rows)
    return out


if __name__ == "__main__":
    meta, w2i, m2i = build_country_crosswalk()
    print(f"Crosswalk: {len(meta)} countries, WHO mapped: {len(w2i)}, M49 mapped: {len(m2i)}")
    with zipfile.ZipFile(RAW_DIR / "iarc_ci5plus/CI5plus_Summary.zip") as zf:
        hdr = pd.read_csv(zf.open("data.csv"), nrows=2)
        print("CI5plus data.csv columns:", list(hdr.columns))
