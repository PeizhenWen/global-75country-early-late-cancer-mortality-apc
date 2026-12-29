#!/usr/bin/env python3
"""
Stage 1 Master Analysis Pipeline for Article 70.
Executes ALL 5 Epidemiologic Modules + 20-Specification Multiverse + GLOBOCAN 2022 Global Anchor:
  Module 1: Global 65+ Country 24-Cancer Early (20-49) vs Late (50-79) Mortality Trends & Within-Country Divergence
            (ICD-10 1994-2024 + 45-year ICD-9 BTL+ICD-10 bridge 1979-2024 + Strict 23-Non-Breast Track)
  Module 2: Strictly Identifiable Holford/Rosenberg Age-Period-Cohort (APC) Analysis
            (40-year CI5plus Incidence Lexis 1978-2017 + 45-year WHO Mortality Lexis 1980-2024 + Pure ICD-10 2000-2024)
  Module 3: Strict <=2017 Calendar-Aligned Paired Incidence-Mortality Overdiagnosis Decomposition (IMDI & dMIR)
            + Orthogonal OECD CT/MRI Scanner Density Validation (Q2 Overdiagnosis vs Q1/Q4/Brain Negative Controls)
  Module 4: 15-to-20 Year Lagged WHO GHO Ecological Metabolic Attribution (Strictly Population-Level Framing)
  Module 5: 2018-2024 Post-2017 Modern Mortality & COVID-19 Disruption Audit + 20-Specification Multiverse + GLOBOCAN Anchor
"""
from __future__ import annotations

import gzip
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from p24_data_loader import (
    AGE_BANDS_12,
    CANCER_SITES,
    RAW_DIR,
    SEGI_W_EARLY_20_49,
    SEGI_W_EARLY_25_49,
    SEGI_W_LATE_50_79,
    SEGI_W_LATE_50_84,
    SITE_META,
    WHO2000_W_EARLY,
    WHO2000_W_LATE,
    build_country_crosswalk,
    load_ci5plus_clean,
    load_gho_oecd_wb_covariates,
    load_wb_5yr_pop,
    load_who_mortality_icd10,
    load_who_mortality_icd10_coding_audit,
    load_who_mortality_icd9_btl,
    load_who_pop,
)
from p24_stats_core import (
    benjamini_hochberg,
    compute_direct_asr,
    dersimonian_laird,
    fit_ecological_ols_hc3,
    fit_holford_apc,
    fit_quasipoisson_eapc,
)

BASE_DIR = CODE_DIR.parents[1]
RES_DIR = BASE_DIR / "_WORK/03_results"
R_IN_DIR = RES_DIR / "r_verify_inputs"
RES_DIR.mkdir(parents=True, exist_ok=True)
R_IN_DIR.mkdir(parents=True, exist_ok=True)


def build_harmonized_population(who_pop: pd.DataFrame, wb_pop: pd.DataFrame) -> pd.DataFrame:
    """
    Combine official WHO mort_pop (primary) with World Bank UN-WPP 5-year age-sex population (gap-fill
    for missing country-years such as USA 2008-2023 and Germany 2021-2023).
    Returns long-format [iso3, year, sex, aidx (0..12), py, pop_source].
    """
    wp = who_pop.copy()
    wp["pop_source"] = "WHO"
    wb = wb_pop.copy()
    wb["pop_source"] = "WB"
    wb["pop_12"] = np.nan  # WB provides 80+ rather than 80-84; 50-79 uses aidx 0..11 identically!

    # Prioritize WHO over WB on (iso3, year, sex)
    both = pd.concat([wp, wb], ignore_index=True)
    both["src_prio"] = (both["pop_source"] != "WHO").astype(int)
    both = both.sort_values(["iso3", "year", "sex", "src_prio"]).drop_duplicates(["iso3", "year", "sex"], keep="first")
    return both.drop(columns=["src_prio"]).reset_index(drop=True)


def to_long_mort(mort_wide: pd.DataFrame, pop_wide: pd.DataFrame, keep_iso3: set) -> pd.DataFrame:
    """Merge wide deaths (d_0..d_12) with wide pop (pop_0..pop_12), enforcing exact sex-specific denominators."""
    mw = mort_wide[mort_wide["iso3"].isin(keep_iso3)].copy()
    pw = pop_wide[pop_wide["iso3"].isin(keep_iso3)].copy()

    # Keep only matching country-year-sex where population exists
    m = mw.merge(pw, on=["iso3", "year", "sex"], how="inner")

    # Reshape 13 age bands (0=20-24 .. 11=75-79, 12=80-84) to long
    d_cols = [f"d_{i}" for i in range(13)]
    p_cols = [f"pop_{i}" for i in range(13)]
    n = len(m)
    # Vectorized stacking for blazing speed
    base = m[["iso3", "year", "sex", "site", "pop_source"]].iloc[np.repeat(np.arange(n), 13)].reset_index(drop=True)
    base["aidx"] = np.tile(np.arange(13, dtype=int), n)
    base["events"] = m[d_cols].values.reshape(-1)
    base["py"] = m[p_cols].values.reshape(-1)

    # Enforce strict sex-specific site eligibility
    female_sites = {s["id"] for s in CANCER_SITES if s["sex"] == "female"}
    male_sites = {s["id"] for s in CANCER_SITES if s["sex"] == "male"}
    keep_mask = (
        ((base["site"].isin(female_sites)) & (base["sex"] == 2))
        | ((base["site"].isin(male_sites)) & (base["sex"] == 1))
        | (~base["site"].isin(female_sites | male_sites))
    )
    base = base[keep_mask].copy()
    return base


def aggregate_both_sexes(df_long: pd.DataFrame) -> pd.DataFrame:
    """Sum male + female events & py for both-sex sites while preserving single-sex sites strictly."""
    return df_long.groupby(["iso3", "year", "site", "aidx"], as_index=False).agg(
        events=("events", "sum"),
        py=("py", "sum"),
        pop_source=("pop_source", lambda s: "WHO" if (s == "WHO").all() else "WB_SUPP"),
    )


def run_module1_mortality(
    mort_agg: pd.DataFrame,
    meta_df: pd.DataFrame,
    icd9_agg: pd.DataFrame,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    """Module 1: Global 65+ Country 24-Cancer Mortality Trends (1994-2024) + 45-Year BTL Bridge (1979-2024)."""
    print("[Module 1] Computing country-site Early (20-49) vs Late (50-79) Poisson EAPCs & DL Meta-Analysis...")
    m12 = mort_agg[mort_agg["aidx"].between(0, 11) & (mort_agg["py"] > 0)].copy()

    # Country-site EAPCs
    cs_rows = []
    for (iso3, site), grp in m12.groupby(["iso3", "site"]):
        ear = grp[grp["aidx"].between(0, 5)]
        lat = grp[grp["aidx"].between(6, 11)]
        res_e = fit_quasipoisson_eapc(ear)
        res_l = fit_quasipoisson_eapc(lat)
        if res_e is None or res_l is None:
            continue
        # Require >= 30 early deaths and >= 100 late deaths & >= 15 yrs for primary stability
        if res_e["n_events"] < 30 or res_l["n_events"] < 100 or res_e["n_years"] < 15:
            continue
        # Compute start (first 3y) and end (last 3y) Segi-Doll ASMR
        yrs = sorted(ear["year"].unique())
        y_first, y_last = yrs[:3], yrs[-3:]
        def _epoch_asr(sub_df, ylist, w, offset_a):
            s = sub_df[sub_df["year"].isin(ylist)].groupby("aidx")[["events", "py"]].sum()
            cnt = np.array([s.loc[a, "events"] if a in s.index else 0.0 for a in range(offset_a, offset_a + len(w))])
            pyv = np.array([s.loc[a, "py"] if a in s.index else 0.0 for a in range(offset_a, offset_a + len(w))])
            return compute_direct_asr(cnt, pyv, w)

        asr_e_start = _epoch_asr(ear, y_first, SEGI_W_EARLY_20_49, 0)
        asr_e_end = _epoch_asr(ear, y_last, SEGI_W_EARLY_20_49, 0)
        asr_l_start = _epoch_asr(lat, y_first, SEGI_W_LATE_50_79, 6)
        asr_l_end = _epoch_asr(lat, y_last, SEGI_W_LATE_50_79, 6)

        dbeta = res_e["beta"] - res_l["beta"]
        dse = float(np.sqrt(res_e["se"] ** 2 + res_l["se"] ** 2))
        deapc = res_e["eapc"] - res_l["eapc"]
        dse_eapc = float(np.sqrt(res_e["se_eapc"] ** 2 + res_l["se_eapc"] ** 2))
        cs_rows.append({
            "iso3": iso3, "site": site,
            "y_min": res_e["y_min"], "y_max": res_e["y_max"], "n_years": res_e["n_years"],
            "events_early": res_e["n_events"], "events_late": res_l["n_events"],
            "beta_early": res_e["beta"], "se_early": res_e["se"], "eapc_early": res_e["eapc"],
            "se_eapc_early": res_e["se_eapc"], "p_early": res_e["pval"], "phi_early": res_e["phi"],
            "beta_late": res_l["beta"], "se_late": res_l["se"], "eapc_late": res_l["eapc"],
            "se_eapc_late": res_l["se_eapc"], "p_late": res_l["pval"], "phi_late": res_l["phi"],
            "delta_beta": dbeta, "se_delta_beta": dse,
            "delta_eapc": deapc, "se_delta_eapc": dse_eapc,
            "asr_early_start": asr_e_start, "asr_early_end": asr_e_end,
            "asr_late_start": asr_l_start, "asr_late_end": asr_l_end,
        })
    cs_df = pd.DataFrame(cs_rows).merge(
        meta_df[["iso3", "name", "who_region", "wb_income", "hdi_value", "hdi_label"]], on="iso3", how="left"
    )

    # DerSimonian-Laird pooling across all countries per cancer site
    site_rows = []
    for s_meta in CANCER_SITES:
        sid = s_meta["id"]
        sub = cs_df[cs_df["site"] == sid]
        if len(sub) < 5:
            continue
        dl_e = dersimonian_laird(sub["beta_early"].values, sub["se_early"].values)
        dl_l = dersimonian_laird(sub["beta_late"].values, sub["se_late"].values)
        dl_d = dersimonian_laird(sub["delta_beta"].values, sub["se_delta_beta"].values)
        def _b2p(d):
            return {
                "eapc": float(100.0 * (np.exp(d["est"]) - 1.0)),
                "lo": float(100.0 * (np.exp(d["ci_lo"]) - 1.0)),
                "hi": float(100.0 * (np.exp(d["ci_hi"]) - 1.0)),
                "pi_lo": float(100.0 * (np.exp(d["pi_lo"]) - 1.0)),
                "pi_hi": float(100.0 * (np.exp(d["pi_hi"]) - 1.0)),
                "p": d["pval"], "I2": d["I2"], "tau2": d["tau2"], "beta": d["est"], "se": d["se"],
            }
        pe, pl, pd_res = _b2p(dl_e), _b2p(dl_l), _b2p(dl_d)
        # Also exact linear pp/yr DL pooling of delta_eapc for direct additive interpretability
        dl_d_pp = dersimonian_laird(sub["delta_eapc"].values, sub["se_delta_eapc"].values)
        site_rows.append({
            "site": sid, "label": s_meta["label"], "icd10": ",".join(s_meta["icd10"]),
            "sex_scope": s_meta["sex"], "group": s_meta["group"],
            "n_countries": int(len(sub)),
            "deaths_early_total": float(sub["events_early"].sum()),
            "deaths_late_total": float(sub["events_late"].sum()),
            "early_eapc": pe["eapc"], "early_lo": pe["lo"], "early_hi": pe["hi"],
            "early_pi_lo": pe["pi_lo"], "early_pi_hi": pe["pi_hi"], "early_tau2": pe["tau2"],
            "early_p": pe["p"], "early_I2": pe["I2"],
            "late_eapc": pl["eapc"], "late_lo": pl["lo"], "late_hi": pl["hi"],
            "late_pi_lo": pl["pi_lo"], "late_pi_hi": pl["pi_hi"], "late_tau2": pl["tau2"],
            "late_p": pl["p"], "late_I2": pl["I2"],
            "delta_beta": pd_res["beta"], "delta_se": pd_res["se"],
            "delta_rr_pct": pd_res["eapc"], "delta_rr_lo": pd_res["lo"], "delta_rr_hi": pd_res["hi"],
            "delta_pi_lo": pd_res["pi_lo"], "delta_pi_hi": pd_res["pi_hi"], "delta_tau2": pd_res["tau2"],
            "delta_p": pd_res["p"], "delta_I2": pd_res["I2"],
            "delta_eapc_pp": dl_d_pp["est"], "delta_pp_lo": dl_d_pp["ci_lo"], "delta_pp_hi": dl_d_pp["ci_hi"], "delta_pp_p": dl_d_pp["pval"],
            "pct_countries_early_pos": float(100.0 * (sub["eapc_early"] > 0).mean()),
            "pct_countries_delta_pos": float(100.0 * (sub["delta_beta"] > 0).mean()),
            "median_asr_early_end": float(sub["asr_early_end"].median()),
            "median_asr_late_end": float(sub["asr_late_end"].median()),
        })
    site_df = pd.DataFrame(site_rows)
    site_df["early_q"] = benjamini_hochberg(site_df["early_p"].values)
    site_df["delta_q"] = benjamini_hochberg(site_df["delta_p"].values)

    # All-24 composite vs Strict 23-Non-Breast Track vs Female Breast Anchor (pooled within each country first!)
    composite_stats = {}
    for track_name, excl_sites in [("all_24_sites", set()), ("non_breast_23_sites", {"Breast"}), ("breast_only", set(SITE_META.keys()) - {"Breast"})]:
        sub_m = m12[~m12["site"].isin(excl_sites)].groupby(["iso3", "year", "aidx"], as_index=False).agg(
            events=("events", "sum"), py=("py", "max")
        )
        # Note: for multi-site sums, compute country-level total cancer events with exact country total both-sex py!
        if track_name != "breast_only":
            # Use max py across both-sex sites per (iso3, year, aidx) = exact total population!
            py_tot = m12[m12["site"] == "Colorectum"][["iso3", "year", "aidx", "py"]].drop_duplicates(["iso3", "year", "aidx"])
            sub_m = m12[~m12["site"].isin(excl_sites)].groupby(["iso3", "year", "aidx"], as_index=False)["events"].sum()
            sub_m = sub_m.merge(py_tot, on=["iso3", "year", "aidx"], how="inner")
        c_rows = []
        for iso3, g in sub_m.groupby("iso3"):
            re_ = fit_quasipoisson_eapc(g[g["aidx"].between(0, 5)])
            rl_ = fit_quasipoisson_eapc(g[g["aidx"].between(6, 11)])
            if re_ and rl_ and re_["n_years"] >= 15 and re_["n_events"] >= 100:
                c_rows.append({
                    "iso3": iso3, "be": re_["beta"], "see": re_["se"],
                    "bl": rl_["beta"], "sel": rl_["se"],
                    "db": re_["beta"] - rl_["beta"], "sed": float(np.sqrt(re_["se"] ** 2 + rl_["se"] ** 2)),
                    "ee": re_["eapc"], "el": rl_["eapc"], "de": re_["eapc"] - rl_["eapc"],
                    "ev_e": re_["n_events"], "ev_l": rl_["n_events"],
                })
        cdf = pd.DataFrame(c_rows)
        de = dersimonian_laird(cdf["be"].values, cdf["see"].values)
        dl = dersimonian_laird(cdf["bl"].values, cdf["sel"].values)
        dd = dersimonian_laird(cdf["db"].values, cdf["sed"].values)
        composite_stats[track_name] = {
            "n_countries": int(len(cdf)),
            "deaths_early": float(cdf["ev_e"].sum()),
            "deaths_late": float(cdf["ev_l"].sum()),
            "early_eapc": float(100.0 * (np.exp(de["est"]) - 1.0)),
            "early_lo": float(100.0 * (np.exp(de["ci_lo"]) - 1.0)),
            "early_hi": float(100.0 * (np.exp(de["ci_hi"]) - 1.0)),
            "early_pi_lo": float(100.0 * (np.exp(de["pi_lo"]) - 1.0)),
            "early_pi_hi": float(100.0 * (np.exp(de["pi_hi"]) - 1.0)),
            "early_tau2": float(de["tau2"]),
            "early_I2": float(de["I2"]),
            "early_p": de["pval"],
            "late_eapc": float(100.0 * (np.exp(dl["est"]) - 1.0)),
            "late_lo": float(100.0 * (np.exp(dl["ci_lo"]) - 1.0)),
            "late_hi": float(100.0 * (np.exp(dl["ci_hi"]) - 1.0)),
            "late_pi_lo": float(100.0 * (np.exp(dl["pi_lo"]) - 1.0)),
            "late_pi_hi": float(100.0 * (np.exp(dl["pi_hi"]) - 1.0)),
            "late_tau2": float(dl["tau2"]),
            "late_I2": float(dl["I2"]),
            "late_p": dl["pval"],
            "delta_rr_pct": float(100.0 * (np.exp(dd["est"]) - 1.0)),
            "delta_lo": float(100.0 * (np.exp(dd["ci_lo"]) - 1.0)),
            "delta_hi": float(100.0 * (np.exp(dd["ci_hi"]) - 1.0)),
            "delta_pi_lo": float(100.0 * (np.exp(dd["pi_lo"]) - 1.0)),
            "delta_pi_hi": float(100.0 * (np.exp(dd["pi_hi"]) - 1.0)),
            "delta_tau2": float(dd["tau2"]),
            "delta_I2": float(dd["I2"]),
            "delta_p": dd["pval"],
            "pct_delta_pos": float(100.0 * (cdf["db"] > 0).mean()),
        }

    # 45-year ICD-9 BTL + ICD-10 bridged secular trends (1979-2024) with explicit ICD-10 step dummy!
    print("[Module 1B] Computing 45-year ICD-9 BTL + ICD-10 bridged secular trends (1979-2024)...")
    icd10_min_yr = m12.groupby("iso3")["year"].min().to_dict()
    i9 = icd9_agg[icd9_agg["aidx"].between(0, 11) & (icd9_agg["py"] > 0)].copy()
    i9["icd10_start"] = i9["iso3"].map(icd10_min_yr).fillna(2050)
    i9 = i9[(i9["year"] >= 1979) & (i9["year"] < i9["icd10_start"])].drop(columns=["icd10_start"])
    i9["is_icd10"] = 0
    m12_b = m12[["iso3", "year", "site", "aidx", "events", "py"]].copy()
    m12_b["is_icd10"] = 1
    btl_sites = [s["id"] for s in CANCER_SITES if len(s["btl9"]) > 0]
    bridge_df = pd.concat([i9[i9["site"].isin(btl_sites)], m12_b[m12_b["site"].isin(btl_sites)]], ignore_index=True)

    b_rows = []
    for (iso3, site), grp in bridge_df.groupby(["iso3", "site"]):
        if grp["year"].nunique() < 30 or grp["year"].min() > 1990 or grp["year"].max() < 2018:
            continue
        re_ = fit_quasipoisson_eapc(grp[grp["aidx"].between(0, 5)], extra_dummy_col="is_icd10")
        rl_ = fit_quasipoisson_eapc(grp[grp["aidx"].between(6, 11)], extra_dummy_col="is_icd10")
        if re_ and rl_ and re_["n_events"] >= 50 and rl_["n_events"] >= 200:
            b_rows.append({
                "iso3": iso3, "site": site, "n_years": re_["n_years"], "y_min": re_["y_min"], "y_max": re_["y_max"],
                "be": re_["beta"], "see": re_["se"], "bl": rl_["beta"], "sel": rl_["se"],
                "db": re_["beta"] - rl_["beta"], "sed": float(np.sqrt(re_["se"] ** 2 + rl_["se"] ** 2)),
            })
    bdf = pd.DataFrame(b_rows)
    bridge_summary = {}
    for sid in btl_sites:
        sub = bdf[bdf["site"] == sid]
        if len(sub) < 5:
            continue
        de = dersimonian_laird(sub["be"].values, sub["see"].values)
        dl = dersimonian_laird(sub["bl"].values, sub["sel"].values)
        dd = dersimonian_laird(sub["db"].values, sub["sed"].values)
        bridge_summary[sid] = {
            "n_countries": int(len(sub)),
            "median_span_yrs": float(sub["n_years"].median()),
            "early_eapc": float(100.0 * (np.exp(de["est"]) - 1.0)),
            "early_lo": float(100.0 * (np.exp(de["ci_lo"]) - 1.0)),
            "early_hi": float(100.0 * (np.exp(de["ci_hi"]) - 1.0)),
            "late_eapc": float(100.0 * (np.exp(dl["est"]) - 1.0)),
            "delta_rr_pct": float(100.0 * (np.exp(dd["est"]) - 1.0)),
            "delta_lo": float(100.0 * (np.exp(dd["ci_lo"]) - 1.0)),
            "delta_hi": float(100.0 * (np.exp(dd["ci_hi"]) - 1.0)),
            "delta_p": dd["pval"],
        }

    # Export clean R verification inputs for Module 1 (e.g. USA/GBR/JPN/BRA/KOR Colorectum & Pancreas + full DL site inputs)
    r_sample = m12[(m12["iso3"].isin(["USA", "GBR", "JPN", "KOR", "AUS", "BRA"])) & (m12["site"].isin(["Colorectum", "Pancreas", "Corpus_uteri", "Lung", "Thyroid"]))].copy()
    r_sample.to_csv(R_IN_DIR / "m1_quasipoisson_sample.csv", index=False)
    cs_df.to_csv(R_IN_DIR / "m1_country_site_eapc.csv", index=False)
    site_df.to_csv(RES_DIR / "site_mortality_summary.csv", index=False)

    return {
        "n_countries_total": int(cs_df["iso3"].nunique()),
        "n_country_site_pairs": int(len(cs_df)),
        "total_deaths_early": float(cs_df["events_early"].sum()),
        "total_deaths_late": float(cs_df["events_late"].sum()),
        "sites": site_df.to_dict(orient="records"),
        "composites": composite_stats,
        "bridge_45yr_1979_2024": bridge_summary,
        "bridge_n_countries_max": int(bdf["iso3"].nunique()) if len(bdf) else 0,
    }, cs_df, site_df


def run_module2_apc(ci5_long40: pd.DataFrame, mort_agg: pd.DataFrame, icd9_agg: pd.DataFrame) -> Dict:
    """
    Module 2: Strictly Identifiable Holford/Rosenberg Age-Period-Cohort (APC) Models.
    1) 40-Year Constant-Panel Incidence Lexis (1978-2017, 8 five-year periods x 12 age bands -> 19 cohorts 1903-1993)
    2) 25-Year Pure ICD-10 Global Mortality Lexis (2000-2024, 5 five-year periods x 12 age bands -> 16 cohorts 1925-2000)
    3) 45-Year Bridged Mortality Lexis (1980-2024, 9 five-year periods x 12 age bands -> 20 cohorts 1905-2000) for core BTL sites!
    """
    print("[Module 2] Fitting strictly identifiable Holford/Rosenberg APC models (40y Incidence & 45y/25y Mortality)...")
    # Helper to build 5-year x 5-year Lexis table for a site
    def _build_lexis(df: pd.DataFrame, site: str, p_starts: List[int], ev_col: str = "events") -> pd.DataFrame:
        sub = df[(df["site"] == site) & (df["aidx"].between(0, 11)) & (df["py"] > 0)].copy()
        # Keep ONLY countries present across ALL periods (constant-country panel for pooled APC!)
        p_bins = []
        for pi, ps in enumerate(p_starts):
            m = (sub["year"] >= ps) & (sub["year"] <= ps + 4)
            if m.any():
                tmp = sub[m].copy()
                tmp["per_idx"] = pi
                tmp["per_mid"] = ps + 2.0
                p_bins.append(tmp)
        if not p_bins:
            return pd.DataFrame()
        cat = pd.concat(p_bins, ignore_index=True)
        # Constant-country panel covering all P periods
        n_p = len(p_starts)
        c_cov = cat.groupby("iso3")["per_idx"].nunique()
        good_c = set(c_cov[c_cov == n_p].index)
        cat = cat[cat["iso3"].isin(good_c)].copy()
        if len(good_c) == 0:
            return pd.DataFrame()
        lex = cat.groupby(["aidx", "per_idx", "per_mid"], as_index=False).agg(
            events=(ev_col, "sum"), py=("py", "sum")
        )
        lex["age_idx"] = lex["aidx"]
        lex["age_band"] = lex["aidx"].map(lambda i: AGE_BANDS_12[i])
        lex["age_mid"] = 22.5 + 5.0 * lex["aidx"]
        lex["cohort_mid"] = lex["per_mid"] - lex["age_mid"]
        lex["n_countries"] = len(good_c)
        return lex

    # Aggregate CI5plus long40 across sex appropriately
    female_sites = {s["id"] for s in CANCER_SITES if s["sex"] == "female"}
    male_sites = {s["id"] for s in CANCER_SITES if s["sex"] == "male"}
    c40 = ci5_long40[
        ((ci5_long40["site"].isin(female_sites)) & (ci5_long40["sex"] == 2))
        | ((ci5_long40["site"].isin(male_sites)) & (ci5_long40["sex"] == 1))
        | (~ci5_long40["site"].isin(female_sites | male_sites))
    ].groupby(["iso3", "year", "site", "aidx"], as_index=False).agg(events=("cases", "sum"), py=("py", "sum"))

    p_inc_40 = [1978, 1983, 1988, 1993, 1998, 2003, 2008, 2013]  # 8 periods: 1978-2017 (40 years!)
    p_mort_25 = [2000, 2005, 2010, 2015, 2020]                   # 5 periods: 2000-2024 (25 years!)
    p_mort_45 = [1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020]  # 9 periods: 1980-2024 (45 years!)

    # Build 45y bridged mortality
    icd10_min_yr = mort_agg.groupby("iso3")["year"].min().to_dict()
    i9 = icd9_agg[icd9_agg["aidx"].between(0, 11) & (icd9_agg["py"] > 0)].copy()
    i9["icd10_start"] = i9["iso3"].map(icd10_min_yr).fillna(2050)
    i9 = i9[(i9["year"] >= 1980) & (i9["year"] < i9["icd10_start"])].drop(columns=["icd10_start"])
    m45_df = pd.concat([i9, mort_agg[["iso3", "year", "site", "aidx", "events", "py"]]], ignore_index=True)

    apc_inc_40 = {}
    apc_mort_25 = {}
    apc_mort_45 = {}
    r_lexis_export = []

    key_apc_sites = [
        "Colorectum", "Pancreas", "Corpus_uteri", "Liver", "Gallbladder",
        "Thyroid", "Kidney", "Prostate", "Melanoma", "Testis",
        "Breast", "Ovary", "NHL", "Hodgkin", "Myeloma", "Leukaemia",
        "Lung", "Larynx", "Stomach", "Cervix", "Bladder", "Oesophagus",
        "Oral_pharynx", "Brain_CNS",
    ]
    for sid in key_apc_sites:
        lex_i = _build_lexis(c40, sid, p_inc_40, "events")
        if len(lex_i) >= 48:
            fit_i = fit_holford_apc(lex_i, ref_cohort_year=1950, step_years=5)
            if fit_i:
                fit_i["n_countries"] = int(lex_i["n_countries"].iloc[0])
                # Nonparametric cohort IRR at matched age 30-34 & 35-39 (1980-85 cohort vs 1950-55 cohort!)
                np_irrs = []
                for a_chk in [2, 3]:  # 30-34 (aidx 2) and 35-39 (aidx 3)
                    sub_a = lex_i[lex_i["age_idx"] == a_chk]
                    r_old = sub_a.iloc[(sub_a["cohort_mid"] - 1950).abs().argmin()]
                    r_new = sub_a.iloc[(sub_a["cohort_mid"] - 1983).abs().argmin()]
                    if r_old["events"] > 0 and r_new["events"] > 0:
                        irr = (r_new["events"] / r_new["py"]) / (r_old["events"] / r_old["py"])
                        np_irrs.append({
                            "age_band": AGE_BANDS_12[a_chk],
                            "coh_ref": int(round(r_old["cohort_mid"])),
                            "coh_new": int(round(r_new["cohort_mid"])),
                            "irr": float(irr),
                        })
                fit_i["nonparametric_cohort_irr"] = np_irrs
                apc_inc_40[sid] = fit_i
                if sid in ("Colorectum", "Pancreas", "Corpus_uteri", "Thyroid", "Kidney", "Lung", "Breast", "Hodgkin", "Oral_pharynx", "Larynx"):
                    tmp = lex_i.copy()
                    tmp["series"] = f"inc40_{sid}"
                    r_lexis_export.append(tmp)

        lex_m25 = _build_lexis(mort_agg, sid, p_mort_25, "events")
        if len(lex_m25) >= 48:
            fit_m25 = fit_holford_apc(lex_m25, ref_cohort_year=1950, step_years=5)
            if fit_m25:
                fit_m25["n_countries"] = int(lex_m25["n_countries"].iloc[0])
                apc_mort_25[sid] = fit_m25
                if sid in ("Colorectum", "Corpus_uteri", "Breast", "Lung"):
                    tmp = lex_m25.copy()
                    tmp["series"] = f"mort25_{sid}"
                    r_lexis_export.append(tmp)

        if len(SITE_META[sid]["btl9"]) > 0:
            lex_m45 = _build_lexis(m45_df, sid, p_mort_45, "events")
            if len(lex_m45) >= 60:
                fit_m45 = fit_holford_apc(lex_m45, ref_cohort_year=1950, step_years=5)
                if fit_m45:
                    fit_m45["n_countries"] = int(lex_m45["n_countries"].iloc[0])
                    apc_mort_45[sid] = fit_m45
                    if sid in ("Colorectum", "Pancreas", "Corpus_uteri", "Lung"):
                        tmp = lex_m45.copy()
                        tmp["series"] = f"mort45_{sid}"
                        r_lexis_export.append(tmp)

    if r_lexis_export:
        pd.concat(r_lexis_export, ignore_index=True).to_csv(R_IN_DIR / "m2_apc_lexis.csv", index=False)

    return {
        "inc_40yr_1978_2017": apc_inc_40,
        "mort_25yr_2000_2024": apc_mort_25,
        "mort_45yr_1980_2024": apc_mort_45,
    }


def run_module3_imdi_oecd(
    ci5_mod: pd.DataFrame,
    ci5_meta: pd.DataFrame,
    mort_agg: pd.DataFrame,
    covs: Dict[str, pd.DataFrame],
    meta_df: pd.DataFrame,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    """
    Module 3: Strict <=2017 Calendar-Aligned Paired Incidence-Mortality Overdiagnosis Decomposition (IMDI & dMIR)
    + Orthogonal OECD CT/MRI Scanner Density Validation (and WHO GHO DEVICES08/09 check).
    """
    print("[Module 3] Computing strict <=2017 paired IMDI, dMIR, 4-Quadrant taxonomy & OECD CT/MRI validation...")
    female_sites = {s["id"] for s in CANCER_SITES if s["sex"] == "female"}
    male_sites = {s["id"] for s in CANCER_SITES if s["sex"] == "male"}
    c_agg = ci5_mod[
        ((ci5_mod["site"].isin(female_sites)) & (ci5_mod["sex"] == 2))
        | ((ci5_mod["site"].isin(male_sites)) & (ci5_mod["sex"] == 1))
        | (~ci5_mod["site"].isin(female_sites | male_sites))
    ].groupby(["iso3", "year", "site", "aidx"], as_index=False).agg(cases=("cases", "sum"), py=("py", "sum"))

    m_pre17 = mort_agg[(mort_agg["year"] <= 2017) & (mort_agg["aidx"].between(0, 11)) & (mort_agg["py"] > 0)].copy()
    c_pre17 = c_agg[(c_agg["year"] <= 2017) & (c_agg["aidx"].between(0, 11)) & (c_agg["py"] > 0)].copy()

    # Exact overlapping country-year calendar alignment (strictly <= 2017!)
    pair_rows = []
    common_iso3 = sorted(set(c_pre17["iso3"].unique()) & set(m_pre17["iso3"].unique()))
    country_windows = {}
    for iso3 in common_iso3:
        y_c = set(c_pre17[c_pre17["iso3"] == iso3]["year"].unique())
        y_m = set(m_pre17[m_pre17["iso3"] == iso3]["year"].unique())
        y_ov = sorted(y_c & y_m)
        if len(y_ov) < 12:
            continue
        country_windows[iso3] = (int(y_ov[0]), int(y_ov[-1]), len(y_ov))
        sub_c = c_pre17[(c_pre17["iso3"] == iso3) & (c_pre17["year"].isin(y_ov))]
        sub_m = m_pre17[(m_pre17["iso3"] == iso3) & (m_pre17["year"].isin(y_ov))]
        y_start_ep = y_ov[:5]
        y_end_ep = y_ov[-5:]

        for s_meta in CANCER_SITES:
            sid = s_meta["id"]
            sc = sub_c[sub_c["site"] == sid]
            sm_ = sub_m[sub_m["site"] == sid]
            if len(sc) == 0 or len(sm_) == 0:
                continue
            for band_lbl, a_lo, a_hi, w_segi in [("early", 0, 5, SEGI_W_EARLY_20_49), ("late", 6, 11, SEGI_W_LATE_50_79)]:
                sc_b = sc[sc["aidx"].between(a_lo, a_hi)]
                sm_b = sm_[sm_["aidx"].between(a_lo, a_hi)]
                ri = fit_quasipoisson_eapc(sc_b, count_col="cases", py_col="py")
                rm = fit_quasipoisson_eapc(sm_b, count_col="events", py_col="py")
                if ri is None or rm is None:
                    continue
                if ri["n_events"] < 30 or rm["n_events"] < 15:
                    continue
                # MIR in first 5y vs last 5y of identical window
                def _asr(df_in, col, ylist):
                    g = df_in[df_in["year"].isin(ylist)].groupby("aidx")[[col, "py"]].sum()
                    ev = np.array([g.loc[a, col] if a in g.index else 0.0 for a in range(a_lo, a_hi + 1)])
                    pv = np.array([g.loc[a, "py"] if a in g.index else 0.0 for a in range(a_lo, a_hi + 1)])
                    return compute_direct_asr(ev, pv, w_segi)
                asir_0, asir_1 = _asr(sc_b, "cases", y_start_ep), _asr(sc_b, "cases", y_end_ep)
                asmr_0, asmr_1 = _asr(sm_b, "events", y_start_ep), _asr(sm_b, "events", y_end_ep)
                mir_0 = (asmr_0 / asir_0) if asir_0 > 0 else np.nan
                mir_1 = (asmr_1 / asir_1) if asir_1 > 0 else np.nan
                dmir = (mir_1 - mir_0) if (np.isfinite(mir_0) and np.isfinite(mir_1)) else np.nan
                imdi_beta = ri["beta"] - rm["beta"]
                imdi_se_beta = float(np.sqrt(ri["se"] ** 2 + rm["se"] ** 2))
                imdi_pp = ri["eapc"] - rm["eapc"]
                imdi_se_pp = float(np.sqrt(ri["se_eapc"] ** 2 + rm["se_eapc"] ** 2))
                pair_rows.append({
                    "iso3": iso3, "site": sid, "band": band_lbl,
                    "y_min": int(y_ov[0]), "y_max": int(y_ov[-1]), "n_years": len(y_ov),
                    "cases": ri["n_events"], "deaths": rm["n_events"],
                    "beta_inc": ri["beta"], "se_inc": ri["se"], "eapc_inc": ri["eapc"], "se_eapc_inc": ri["se_eapc"],
                    "beta_mort": rm["beta"], "se_mort": rm["se"], "eapc_mort": rm["eapc"], "se_eapc_mort": rm["se_eapc"],
                    "imdi_beta": imdi_beta, "se_imdi_beta": imdi_se_beta,
                    "imdi_pp": imdi_pp, "se_imdi_pp": imdi_se_pp,
                    "asir_0": asir_0, "asir_1": asir_1, "asmr_0": asmr_0, "asmr_1": asmr_1,
                    "mir_0": mir_0, "mir_1": mir_1, "delta_mir": dmir,
                })
    pair_df = pd.DataFrame(pair_rows)

    # Pool Early & Late IMDI, EAPC_inc, EAPC_mort, dMIR per cancer site & assign Objective 4-Quadrant Taxonomy!
    site_imdi_rows = []
    for s_meta in CANCER_SITES:
        sid = s_meta["id"]
        se = pair_df[(pair_df["site"] == sid) & (pair_df["band"] == "early")]
        sl = pair_df[(pair_df["site"] == sid) & (pair_df["band"] == "late")]
        if len(se) < 5:
            continue
        dl_ie = dersimonian_laird(se["beta_inc"].values, se["se_inc"].values)
        dl_me = dersimonian_laird(se["beta_mort"].values, se["se_mort"].values)
        dl_imde = dersimonian_laird(se["imdi_pp"].values, se["se_imdi_pp"].values)
        dl_il = dersimonian_laird(sl["beta_inc"].values, sl["se_inc"].values) if len(sl) >= 5 else None
        dl_ml = dersimonian_laird(sl["beta_mort"].values, sl["se_mort"].values) if len(sl) >= 5 else None
        dl_imdl = dersimonian_laird(sl["imdi_pp"].values, sl["se_imdi_pp"].values) if len(sl) >= 5 else None

        inc_e = float(100.0 * (np.exp(dl_ie["est"]) - 1.0))
        inc_e_lo = float(100.0 * (np.exp(dl_ie["ci_lo"]) - 1.0))
        inc_e_hi = float(100.0 * (np.exp(dl_ie["ci_hi"]) - 1.0))
        mort_e = float(100.0 * (np.exp(dl_me["est"]) - 1.0))
        mort_e_lo = float(100.0 * (np.exp(dl_me["ci_lo"]) - 1.0))
        mort_e_hi = float(100.0 * (np.exp(dl_me["ci_hi"]) - 1.0))
        imdi_e = dl_imde["est"]
        mir_0_med = float(se["mir_0"].median())
        mir_1_med = float(se["mir_1"].median())
        dmir_med = float(se["delta_mir"].median())
        rel_dmir_pct = float(100.0 * (mir_1_med - mir_0_med) / mir_0_med) if mir_0_med > 0 else np.nan

        # Objective quantitative 4-Quadrant Epidemiologic Classifier (Early-Onset 20-49, strictly <=2017):
        # Diagnostic Share of IMDI = EAPC_inc / (EAPC_inc - EAPC_mort) is strictly defined ONLY when
        # incidence rises (inc_e > 0) AND mortality declines (mort_e < 0); NaN when mortality also rises!
        diag_share_pct = float(100.0 * inc_e / (inc_e - mort_e)) if (inc_e > 0 and mort_e < 0) else None
        if inc_e >= 1.50 and imdi_e >= 2.50 and (diag_share_pct is not None) and diag_share_pct >= 50.0:
            quad = "Q2_Overdiagnosis"
        elif inc_e > 0.50 and mort_e > -0.50:
            quad = "Q1_True_Etiologic"
        elif inc_e > 0.20 and mort_e <= -0.50:
            quad = "Q3_Treatment_Offset"
        else:
            quad = "Q4_Prevention_Decline"

        site_imdi_rows.append({
            "site": sid, "label": s_meta["label"], "quadrant": quad,
            "diag_share_pct": diag_share_pct,
            "n_countries_paired": int(len(se)),
            "early_inc_eapc": inc_e, "early_inc_lo": inc_e_lo, "early_inc_hi": inc_e_hi, "early_inc_p": dl_ie["pval"],
            "early_mort_eapc": mort_e, "early_mort_lo": mort_e_lo, "early_mort_hi": mort_e_hi, "early_mort_p": dl_me["pval"],
            "early_imdi_pp": imdi_e, "early_imdi_lo": dl_imde["ci_lo"], "early_imdi_hi": dl_imde["ci_hi"], "early_imdi_p": dl_imde["pval"],
            "late_inc_eapc": float(100.0 * (np.exp(dl_il["est"]) - 1.0)) if dl_il else np.nan,
            "late_mort_eapc": float(100.0 * (np.exp(dl_ml["est"]) - 1.0)) if dl_ml else np.nan,
            "late_imdi_pp": dl_imdl["est"] if dl_imdl else np.nan,
            "mir_start_med": mir_0_med, "mir_end_med": mir_1_med,
            "delta_mir_med": dmir_med, "rel_delta_mir_pct": rel_dmir_pct,
            "early_cases_total": float(se["cases"].sum()),
            "early_deaths_total": float(se["deaths"].sum()),
        })
    site_imdi_df = pd.DataFrame(site_imdi_rows)
    site_imdi_df["early_imdi_q"] = benjamini_hochberg(site_imdi_df["early_imdi_p"].values)

    # Orthogonal OECD CT_SCAN + MRI Scanner Density Validation against Country-Level Early IMDI!
    oecd = covs["oecd_tech"]
    o_piv = oecd[oecd["year"].between(2005, 2017)].groupby(["iso3", "MEDICAL_TECH"])["val"].mean().unstack("MEDICAL_TECH").reset_index()
    o_piv["ct_mri_per_m"] = o_piv.get("CT_SCAN", np.nan).fillna(0) + o_piv.get("MRI", np.nan).fillna(0)
    o_piv.loc[o_piv["CT_SCAN"].isna() & o_piv["MRI"].isna(), "ct_mri_per_m"] = np.nan

    # Also compute scanner density growth (late 2013-2017 minus early 2000-2006)
    o_e = oecd[oecd["year"].between(1998, 2006) & oecd["MEDICAL_TECH"].isin(["CT_SCAN", "MRI"])].groupby(["iso3", "MEDICAL_TECH"])["val"].mean().groupby("iso3").sum()
    o_l = oecd[oecd["year"].between(2012, 2017) & oecd["MEDICAL_TECH"].isin(["CT_SCAN", "MRI"])].groupby(["iso3", "MEDICAL_TECH"])["val"].mean().groupby("iso3").sum()
    o_growth = (o_l - o_e).rename("ct_mri_growth").reset_index()
    o_piv = o_piv.merge(o_growth, on="iso3", how="left")

    # Correlate CT+MRI density with country-level early IMDI & early ASIR EAPC by quadrant and key sites!
    early_pair = pair_df[pair_df["band"] == "early"].merge(site_imdi_df[["site", "quadrant"]], on="site", how="left")
    quad_country = early_pair.groupby(["iso3", "quadrant"], as_index=False).agg(
        mean_imdi=("imdi_pp", "mean"), mean_inc_eapc=("eapc_inc", "mean"), mean_mort_eapc=("eapc_mort", "mean")
    )
    oecd_val = {}
    oecd_r_rows = []
    for q_lbl in ["Q2_Overdiagnosis", "Q1_True_Etiologic", "Q3_Treatment_Offset", "Q4_Prevention_Decline"]:
        sub = quad_country[quad_country["quadrant"] == q_lbl].merge(o_piv, on="iso3", how="inner").dropna(subset=["ct_mri_per_m", "mean_imdi"])
        if len(sub) >= 8:
            rho, p_rho = stats.spearmanr(sub["ct_mri_per_m"], sub["mean_imdi"])
            r_p, p_r = stats.pearsonr(np.log1p(sub["ct_mri_per_m"]), sub["mean_imdi"])
            rho_inc, p_inc = stats.spearmanr(sub["ct_mri_per_m"], sub["mean_inc_eapc"])
            oecd_val[q_lbl] = {
                "n_countries": int(len(sub)),
                "spearman_rho_imdi": float(rho), "spearman_p_imdi": float(p_rho),
                "pearson_r_log_ctmri_imdi": float(r_p), "pearson_p_imdi": float(p_r),
                "spearman_rho_inc_eapc": float(rho_inc), "spearman_p_inc_eapc": float(p_inc),
            }
            sub["target"] = q_lbl
            oecd_r_rows.append(sub[["iso3", "target", "ct_mri_per_m", "mean_imdi", "mean_inc_eapc"]])
    # Also individual imaging-sentinel sites (Thyroid, Kidney, Prostate, Melanoma) vs Q1/Q3 & Brain_CNS negative control!
    for sid in ["Thyroid", "Kidney", "Prostate", "Melanoma", "Colorectum", "Pancreas", "Corpus_uteri", "Breast", "Lung", "Brain_CNS"]:
        sub = early_pair[early_pair["site"] == sid].merge(o_piv, on="iso3", how="inner").dropna(subset=["ct_mri_per_m", "imdi_pp", "asir_1", "mir_1"])
        if len(sub) >= 8:
            rho, p_rho = stats.spearmanr(sub["ct_mri_per_m"], sub["imdi_pp"])
            rho_inc, p_inc = stats.spearmanr(sub["ct_mri_per_m"], sub["eapc_inc"])
            rho_asir, p_asir = stats.spearmanr(sub["ct_mri_per_m"], sub["asir_1"])
            rho_mir, p_mir = stats.spearmanr(sub["ct_mri_per_m"], sub["mir_1"])
            oecd_val[f"site_{sid}"] = {
                "n_countries": int(len(sub)),
                "spearman_rho_imdi": float(rho), "spearman_p_imdi": float(p_rho),
                "spearman_rho_inc_eapc": float(rho_inc), "spearman_p_inc_eapc": float(p_inc),
                "spearman_rho_asir": float(rho_asir), "spearman_p_asir": float(p_asir),
                "spearman_rho_mir": float(rho_mir), "spearman_p_mir": float(p_mir),
            }
            tmp = sub[["iso3", "ct_mri_per_m", "imdi_pp", "eapc_inc", "asir_1", "mir_1"]].rename(
                columns={"imdi_pp": "mean_imdi", "eapc_inc": "mean_inc_eapc"}
            )
            tmp["target"] = f"site_{sid}"
            oecd_r_rows.append(tmp)

    # National / near-national registry-only sensitivity (strictly excluding small single-city/provincial registries!)
    # National/near-national: single national registry (no comma in label) OR wide national-coverage panels (USA NPCR 45 states, GBR 3 nations, AUS 7 states, CAN)
    nat_iso3 = set()
    for _, rm in ci5_meta.iterrows():
        iso = rm["iso3"]
        lbl = str(rm["registry_labels"])
        if iso in ("USA", "GBR", "CAN", "AUS") or (int(rm["n_registries"]) == 1 and "," not in lbl):
            nat_iso3.add(iso)
    nat_iso3 = nat_iso3 & set(country_windows.keys())
    nat_sens = {}
    for sid in ["Thyroid", "Prostate", "Multiple_myeloma" if False else "Myeloma", "Kidney", "Melanoma", "Testis", "Colorectum", "Corpus_uteri", "Breast", "Lung"]:
        se_n = pair_df[(pair_df["site"] == sid) & (pair_df["band"] == "early") & (pair_df["iso3"].isin(nat_iso3))]
        if len(se_n) >= 5:
            dl_in = dersimonian_laird(se_n["imdi_pp"].values, se_n["se_imdi_pp"].values)
            dl_incn = dersimonian_laird(se_n["beta_inc"].values, se_n["se_inc"].values)
            dl_mortn = dersimonian_laird(se_n["beta_mort"].values, se_n["se_mort"].values)
            nat_sens[sid] = {
                "n_countries": int(len(se_n)),
                "early_inc_eapc": float(100.0 * (np.exp(dl_incn["est"]) - 1.0)),
                "early_mort_eapc": float(100.0 * (np.exp(dl_mortn["est"]) - 1.0)),
                "early_imdi_pp": float(dl_in["est"]),
                "early_imdi_lo": float(dl_in["ci_lo"]),
                "early_imdi_hi": float(dl_in["ci_hi"]),
                "median_imdi_pp": float(se_n["imdi_pp"].median()),
            }

    pair_df.to_csv(R_IN_DIR / "m3_paired_imdi.csv", index=False)
    site_imdi_df.to_csv(RES_DIR / "paired_imdi_summary.csv", index=False)
    if oecd_r_rows:
        pd.concat(oecd_r_rows, ignore_index=True).to_csv(R_IN_DIR / "m3_oecd_validation.csv", index=False)

    return {
        "n_paired_countries": int(len(country_windows)),
        "n_national_registry_countries": int(len(nat_iso3)),
        "national_registry_iso3": sorted(nat_iso3),
        "national_registry_sensitivity": nat_sens,
        "country_windows": country_windows,
        "ci5_registry_panels": ci5_meta.to_dict(orient="records"),
        "sites": site_imdi_df.to_dict(orient="records"),
        "quadrant_counts": site_imdi_df["quadrant"].value_counts().to_dict(),
        "oecd_ct_mri_validation": oecd_val,
    }, pair_df, site_imdi_df


def run_module4_ecological_metabolic(
    cs_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    covs: Dict[str, pd.DataFrame],
    meta_df: pd.DataFrame,
) -> Dict:
    """
    Module 4: 15-to-20 Year Lagged WHO GHO Ecological Metabolic Attribution (Strictly Population-Level Framing!).
    Links lagged Obesity (1995-2000 baseline & 1990-2005 change), Diabetes (1995-2000), Alcohol (2000),
    Smoking (2000), adjusted for log(GDP per capita) & log(Health Expenditure per capita), to country-level
    early-onset mortality & incidence EAPCs across Q1 metabolic sites vs Tobacco positive control & Brain CNS negative control.
    """
    print("[Module 4] Fitting 15-20 year lagged WHO GHO ecological attribution models (HC3-robust OLS/WLS)...")
    def _mean_win(df, y0, y1, col_name):
        return df[df["year"].between(y0, y1)].groupby("iso3", as_index=False)["val"].mean().rename(columns={"val": col_name})

    ob_lag = _mean_win(covs["obesity"], 1995, 2000, "obesity_1995_2000")
    ob_90 = _mean_win(covs["obesity"], 1988, 1992, "ob_90")
    ob_05 = _mean_win(covs["obesity"], 2003, 2007, "ob_05")
    ob_chg = ob_90.merge(ob_05, on="iso3", how="inner")
    ob_chg["obesity_change_15yr"] = ob_chg["ob_05"] - ob_chg["ob_90"]

    diab_lag = _mean_win(covs["diabetes"], 1995, 2000, "diabetes_1995_2000")
    alc_lag = _mean_win(covs["alcohol"], 2000, 2004, "alcohol_2000_2004")
    smk_lag = _mean_win(covs["smoking"], 2000, 2004, "smoking_2000_2004")
    gdp = _mean_win(covs["gdp_pc"], 2005, 2015, "gdp_pc")
    gdp["log_gdp"] = np.log(gdp["gdp_pc"].clip(lower=100))
    che = _mean_win(covs["che_pc"], 2005, 2015, "che_pc")
    che["log_che"] = np.log(che["che_pc"].clip(lower=10))

    cov_panel = (
        meta_df[["iso3", "name", "who_region", "wb_income", "hdi_value"]]
        .merge(ob_lag, on="iso3", how="left")
        .merge(ob_chg[["iso3", "obesity_change_15yr"]], on="iso3", how="left")
        .merge(diab_lag, on="iso3", how="left")
        .merge(alc_lag, on="iso3", how="left")
        .merge(smk_lag, on="iso3", how="left")
        .merge(gdp[["iso3", "log_gdp"]], on="iso3", how="left")
        .merge(che[["iso3", "log_che"]], on="iso3", how="left")
    )

    x_primary = ["obesity_1995_2000", "diabetes_1995_2000", "alcohol_2000_2004", "smoking_2000_2004", "log_gdp"]
    x_change = ["obesity_change_15yr", "diabetes_1995_2000", "alcohol_2000_2004", "smoking_2000_2004", "log_gdp"]

    # Build Q1 Obesity-Related Composite (Colorectum, Pancreas, Corpus_uteri, Liver, Gallbladder) per country!
    q1_sites = ["Colorectum", "Pancreas", "Corpus_uteri", "Liver", "Gallbladder"]
    q1_mort_c = cs_df[cs_df["site"].isin(q1_sites)].groupby("iso3", as_index=False).agg(
        y_eapc=("eapc_early", "mean"),
        y_delta=("delta_eapc", "mean"),
        inv_var=("se_eapc_early", lambda s: float(1.0 / max(0.04, np.mean(s ** 2)))),
    )
    q1_mort_c["target"] = "Q1_Metabolic_Composite_Mort"

    eco_results = {}
    r_eco_export = []

    # 1. Mortality ecological models (60+ countries!)
    targets_mort = [
        ("Q1_Metabolic_Composite_Mort", q1_mort_c),
    ]
    for sid in ["Colorectum", "Pancreas", "Corpus_uteri", "Kidney", "Liver", "Breast", "Lung", "Stomach", "Brain_CNS"]:
        sub = cs_df[cs_df["site"] == sid][["iso3", "eapc_early", "delta_eapc", "se_eapc_early", "asr_early_end"]].copy()
        sub = sub.rename(columns={"eapc_early": "y_eapc", "delta_eapc": "y_delta"})
        sub["y_log_asr"] = np.log(sub["asr_early_end"].clip(lower=0.01))
        sub["inv_var"] = 1.0 / np.maximum(0.05, sub["se_eapc_early"] ** 2)
        sub["target"] = f"Mort_{sid}"
        targets_mort.append((f"Mort_{sid}", sub))

    for tname, tdf in targets_mort:
        m = tdf.merge(cov_panel, on="iso3", how="inner")
        res_ols = fit_ecological_ols_hc3(m, "y_eapc", x_primary)
        res_wls = fit_ecological_ols_hc3(m, "y_eapc", x_primary, weight_col="inv_var")
        res_chg = fit_ecological_ols_hc3(m, "y_eapc", x_change)
        res_del = fit_ecological_ols_hc3(m, "y_delta", x_primary)
        res_lvl = fit_ecological_ols_hc3(m, "y_log_asr", x_primary) if "y_log_asr" in m.columns else None
        # Bivariate Spearman for obesity & smoking
        sub_ob = m[["obesity_1995_2000", "y_eapc", "y_delta"]].dropna()
        rho_ob, p_ob = stats.spearmanr(sub_ob["obesity_1995_2000"], sub_ob["y_eapc"]) if len(sub_ob) >= 10 else (np.nan, np.nan)
        rho_ob_d, p_ob_d = stats.spearmanr(sub_ob["obesity_1995_2000"], sub_ob["y_delta"]) if len(sub_ob) >= 10 else (np.nan, np.nan)
        sub_smk = m[["smoking_2000_2004", "y_eapc"]].dropna()
        rho_smk, p_smk = stats.spearmanr(sub_smk["smoking_2000_2004"], sub_smk["y_eapc"]) if len(sub_smk) >= 10 else (np.nan, np.nan)
        eco_results[tname] = {
            "ols_hc3": res_ols, "wls_hc3": res_wls, "ols_obesity_change_hc3": res_chg,
            "ols_delta_eapc_hc3": res_del, "ols_log_asmr_end_hc3": res_lvl,
            "spearman_obesity_eapc": {"rho": float(rho_ob), "p": float(p_ob), "n": int(len(sub_ob))},
            "spearman_obesity_delta": {"rho": float(rho_ob_d), "p": float(p_ob_d), "n": int(len(sub_ob))},
            "spearman_smoking_eapc": {"rho": float(rho_smk), "p": float(p_smk), "n": int(len(sub_smk))},
        }
        if tname in ("Q1_Metabolic_Composite_Mort", "Mort_Colorectum", "Mort_Corpus_uteri", "Mort_Kidney", "Mort_Pancreas", "Mort_Lung", "Mort_Brain_CNS"):
            cols_exp = ["iso3", "target", "y_eapc", "y_delta", "inv_var"] + x_primary + ["obesity_change_15yr"]
            if "y_log_asr" in m.columns:
                cols_exp.append("y_log_asr")
            r_eco_export.append(m[cols_exp])

    # 2. Incidence ecological models (<=2017 paired CI5plus countries!)
    ep = pair_df[pair_df["band"] == "early"]
    for sid in ["Colorectum", "Pancreas", "Corpus_uteri", "Thyroid", "Lung", "Brain_CNS"]:
        sub = ep[ep["site"] == sid][["iso3", "eapc_inc", "se_eapc_inc"]].rename(columns={"eapc_inc": "y_eapc"}).copy()
        sub["inv_var"] = 1.0 / np.maximum(0.05, sub["se_eapc_inc"] ** 2)
        m = sub.merge(cov_panel, on="iso3", how="inner")
        res_ols = fit_ecological_ols_hc3(m, "y_eapc", x_primary)
        sub_ob = m[["obesity_1995_2000", "y_eapc"]].dropna()
        rho_ob, p_ob = stats.spearmanr(sub_ob["obesity_1995_2000"], sub_ob["y_eapc"]) if len(sub_ob) >= 10 else (np.nan, np.nan)
        eco_results[f"Inc_{sid}"] = {
            "ols_hc3": res_ols,
            "spearman_obesity_eapc": {"rho": float(rho_ob), "p": float(p_ob), "n": int(len(sub_ob))},
        }

    if r_eco_export:
        pd.concat(r_eco_export, ignore_index=True).to_csv(R_IN_DIR / "m4_ecological_panel.csv", index=False)

    return eco_results


def run_module5_covid_multiverse_globocan(
    mort_long_raw: pd.DataFrame,
    mort_agg: pd.DataFrame,
    icd9_agg: pd.DataFrame,
    cs_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    tot_pop_df: pd.DataFrame,
) -> Dict:
    """
    Module 5:
      A. 2018-2024 Post-2017 Modern Mortality & COVID-19 Disruption Audit (O/E ratios vs 2010-2019 Poisson baseline)
      B. 20-Specification Multiverse Sensitivity Analysis across Core Q1 & 23-Non-Breast Composite
      C. IARC GLOBOCAN 2022 (v3/2024) 185-Country Global Early (20-49) vs Late (50+) Anchor
    """
    print("[Module 5A] Running 2020-2024 COVID-19 disruption O/E Poisson audit...")
    m12 = mort_agg[mort_agg["aidx"].between(0, 11) & (mort_agg["py"] > 0)].copy()

    # Aggregate 24-site all-cancer and key screen-sensitive vs non-screened clusters
    import statsmodels.api as sm

    covid_clusters = {
        "All_24_Cancers": set(SITE_META.keys()),
        "Non_Breast_23": set(SITE_META.keys()) - {"Breast"},
        "Colorectum": {"Colorectum"},
        "Breast": {"Breast"},
        "Pancreas": {"Pancreas"},
        "Lung": {"Lung"},
    }
    py_ref = m12[m12["site"] == "Colorectum"][["iso3", "year", "aidx", "py"]].drop_duplicates(["iso3", "year", "aidx"])
    covid_out = {}
    r_covid_raw_frames = []
    r_covid_bench = {}
    for cname, sset in covid_clusters.items():
        if cname == "Breast":
            sub = m12[m12["site"] == "Breast"][["iso3", "year", "aidx", "events", "py"]].copy()
        else:
            sub = m12[m12["site"].isin(sset)].groupby(["iso3", "year", "aidx"], as_index=False)["events"].sum()
            sub = sub.merge(py_ref, on=["iso3", "year", "aidx"], how="inner")

        # Require countries with >= 8 years in 2010-2019 AND >= 2 years in 2020-2024
        base_yrs = sub[sub["year"].between(2010, 2019)].groupby("iso3")["year"].nunique()
        post_yrs = sub[sub["year"].between(2020, 2024)].groupby("iso3")["year"].nunique()
        elig = sorted(set(base_yrs[base_yrs >= 8].index) & set(post_yrs[post_yrs >= 2].index))
        # Balanced constant-country 2020-2023 panel: countries reporting ALL 4 years 2020, 2021, 2022, 2023!
        post4 = sub[sub["year"].between(2020, 2023)].groupby("iso3")["year"].nunique()
        elig_bal20_23 = set(base_yrs[base_yrs >= 8].index) & set(post4[post4 == 4].index)

        band_out = {}
        bal_out = {}
        for blbl, alo, ahi in [("early_20_49", 0, 5), ("late_50_79", 6, 11)]:
            yr_obs = {y: 0.0 for y in range(2020, 2025)}
            yr_exp = {y: 0.0 for y in range(2020, 2025)}
            yr_nc = {y: 0 for y in range(2020, 2025)}
            yr_country_logoe = {y: [] for y in range(2020, 2025)}
            bal_obs = {y: 0.0 for y in range(2020, 2024)}
            bal_exp = {y: 0.0 for y in range(2020, 2024)}
            bal_nc = {y: 0 for y in range(2020, 2024)}
            s5_obs, s5_exp = 0.0, 0.0
            for iso3 in elig:
                g = sub[(sub["iso3"] == iso3) & (sub["aidx"].between(alo, ahi))]
                g_pre = g[g["year"].between(2010, 2019)]
                g_post = g[g["year"].between(2020, 2024)]
                if g_pre["events"].sum() < 40 or len(g_post) == 0:
                    continue
                if cname == "All_24_Cancers" and iso3 in ("USA", "GBR", "JPN", "BRA", "KOR"):
                    tmp_raw = g[g["year"].between(2010, 2024)][["iso3", "year", "aidx", "events", "py"]].copy()
                    tmp_raw["band"] = blbl
                    r_covid_raw_frames.append(tmp_raw)
                ages = sorted(g_pre["aidx"].unique())
                def _X(df_in):
                    cols = [np.ones(len(df_in))]
                    for a in ages[1:]:
                        cols.append((df_in["aidx"].values == a).astype(float))
                    cols.append(df_in["year"].values.astype(float) - 2014.5)
                    return np.column_stack(cols)
                try:
                    res = sm.GLM(
                        g_pre["events"].values.astype(float),
                        _X(g_pre),
                        family=sm.families.Poisson(),
                        offset=np.log(g_pre["py"].values.astype(float)),
                    ).fit(maxiter=80)
                    if not res.converged:
                        continue
                    pred = res.predict(_X(g_post), offset=np.log(g_post["py"].values.astype(float)))
                    g_post = g_post.copy()
                    g_post["exp"] = pred
                    for yr, yg in g_post.groupby("year"):
                        yr_i = int(yr)
                        if yr_i in yr_obs:
                            o_v = float(yg["events"].sum())
                            e_v = float(yg["exp"].sum())
                            yr_obs[yr_i] += o_v
                            yr_exp[yr_i] += e_v
                            yr_nc[yr_i] += 1
                            if o_v > 0 and e_v > 0:
                                yr_country_logoe[yr_i].append((np.log(o_v / e_v), 1.0 / np.sqrt(o_v)))
                            if iso3 in elig_bal20_23 and yr_i in bal_obs:
                                bal_obs[yr_i] += o_v
                                bal_exp[yr_i] += e_v
                                bal_nc[yr_i] += 1
                            if cname == "All_24_Cancers" and iso3 in ("USA", "GBR", "JPN", "BRA", "KOR"):
                                s5_obs += o_v
                                s5_exp += e_v
                except Exception:
                    continue
            if cname == "All_24_Cancers" and s5_exp > 0:
                r_covid_bench[blbl] = {"obs": s5_obs, "exp": s5_exp, "oe_ratio": float(s5_obs / s5_exp)}
            yr_res = {}
            for y in range(2020, 2025):
                obs, exp = yr_obs[y], yr_exp[y]
                if exp > 0 and yr_nc[y] >= 10:
                    oe = obs / exp
                    se_log = 1.0 / np.sqrt(max(obs, 1.0))
                    # Also compute DerSimonian-Laird country-level random-effects pooled log-O/E CI!
                    pts = yr_country_logoe[y]
                    dl_oe = dersimonian_laird(np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) if len(pts) >= 5 else None
                    yr_res[str(y)] = {
                        "n_countries": yr_nc[y], "obs": obs, "exp": exp,
                        "oe_ratio": float(oe), "pct_diff": float(100.0 * (oe - 1.0)),
                        "ci_lo": float(np.exp(np.log(oe) - 1.96 * se_log)),
                        "ci_hi": float(np.exp(np.log(oe) + 1.96 * se_log)),
                        "dl_oe_ratio": float(np.exp(dl_oe["est"])) if dl_oe else float(oe),
                        "dl_ci_lo": float(np.exp(dl_oe["ci_lo"])) if dl_oe else float(np.exp(np.log(oe) - 1.96 * se_log)),
                        "dl_ci_hi": float(np.exp(dl_oe["ci_hi"])) if dl_oe else float(np.exp(np.log(oe) + 1.96 * se_log)),
                        "provisional_partial": bool(y == 2024),
                    }
            band_out[blbl] = yr_res
            bal_res = {}
            for y in range(2020, 2024):
                if bal_exp[y] > 0 and bal_nc[y] >= 10:
                    oe_b = bal_obs[y] / bal_exp[y]
                    bal_res[str(y)] = {"n_countries": bal_nc[y], "obs": bal_obs[y], "exp": bal_exp[y], "oe_ratio": float(oe_b)}
            bal_out[blbl] = bal_res
        covid_out[cname] = {"n_eligible_countries": len(elig), "bands": band_out, "balanced_2020_2023": bal_out}

    if r_covid_raw_frames:
        pd.concat(r_covid_raw_frames, ignore_index=True).to_csv(R_IN_DIR / "m5_covid_raw_panel.csv", index=False)

    # -------------------------------------------------------------------------
    # Module 5B: 20-Specification Multiverse Sensitivity Analysis (Colorectum + Q1 Composite)
    # -------------------------------------------------------------------------
    print("[Module 5B] Running 20-Specification Multiverse Sensitivity Analysis...")
    # Precompute mean country population for >=2M filter
    mean_pop = tot_pop_df[tot_pop_df["year"].between(2005, 2020)].groupby("iso3")["val"].mean().to_dict()
    inc_map = meta_df.set_index("iso3")["wb_income"].to_dict()
    reg_map = meta_df.set_index("iso3")["who_region"].to_dict()

    def _run_spec(
        spec_id: str, label: str, df_in: pd.DataFrame,
        early_range: Tuple[int, int] = (0, 5), late_range: Tuple[int, int] = (6, 11),
        year_min: int = 1994, year_max: int = 2024, min_yrs: int = 12,
        iso3_filter=None, sex_filter=None, pop_src_filter=None,
        use_wls_asr: bool = False, w_early=SEGI_W_EARLY_20_49, w_late=SEGI_W_LATE_50_79,
        extra_dummy: str = None, target_site: str = "Colorectum",
    ) -> Dict:
        sub = df_in[(df_in["site"] == target_site) & (df_in["year"].between(year_min, year_max)) & (df_in["py"] > 0)].copy()
        if iso3_filter is not None:
            sub = sub[sub["iso3"].isin(iso3_filter)]
        if sex_filter is not None and "sex" in sub.columns:
            sub = sub[sub["sex"] == sex_filter]
        if pop_src_filter is not None:
            sub = sub[sub["pop_source"] == pop_src_filter]
        if "sex" in sub.columns:
            sub = sub.groupby(["iso3", "year", "aidx"] + ([extra_dummy] if extra_dummy else []), as_index=False).agg(
                events=("events", "sum"), py=("py", "sum")
            )
        rows = []
        for iso3, g in sub.groupby("iso3"):
            ge = g[g["aidx"].between(early_range[0], early_range[1])]
            gl = g[g["aidx"].between(late_range[0], late_range[1])]
            if ge["year"].nunique() < min_yrs or ge["events"].sum() < 25 or gl["events"].sum() < 80:
                continue
            if use_wls_asr:
                # Log-linear OLS on annual directly age-standardized rate (classic Joinpoint 0-joinpoint analog!)
                def _asr_slope(gdf, a0, a1, w):
                    yr_l, r_l = [], []
                    for yr, yg in gdf.groupby("year"):
                        s = yg.set_index("aidx")
                        ev = np.array([s.loc[a, "events"] if a in s.index else 0.0 for a in range(a0, a1 + 1)])
                        pv = np.array([s.loc[a, "py"] if a in s.index else 0.0 for a in range(a0, a1 + 1)])
                        rate = compute_direct_asr(ev, pv, w)
                        if rate > 0:
                            yr_l.append(float(yr))
                            r_l.append(np.log(rate))
                    if len(yr_l) < min_yrs:
                        return None
                    x = np.array(yr_l) - np.mean(yr_l)
                    y = np.array(r_l)
                    mod = sm.OLS(y, sm.add_constant(x)).fit()
                    return {"beta": float(mod.params[1]), "se": float(mod.bse[1])}
                re_ = _asr_slope(ge, early_range[0], early_range[1], w_early)
                rl_ = _asr_slope(gl, late_range[0], late_range[1], w_late)
            else:
                re_ = fit_quasipoisson_eapc(ge, extra_dummy_col=extra_dummy)
                rl_ = fit_quasipoisson_eapc(gl, extra_dummy_col=extra_dummy)
            if re_ and rl_:
                rows.append({
                    "be": re_["beta"], "see": re_["se"], "bl": rl_["beta"], "sel": rl_["se"],
                    "db": re_["beta"] - rl_["beta"], "sed": float(np.sqrt(re_["se"] ** 2 + rl_["se"] ** 2)),
                })
        if len(rows) < 5:
            return {"spec_id": spec_id, "label": label, "n_countries": len(rows)}
        rdf = pd.DataFrame(rows)
        de = dersimonian_laird(rdf["be"].values, rdf["see"].values)
        dl = dersimonian_laird(rdf["bl"].values, rdf["sel"].values)
        dd = dersimonian_laird(rdf["db"].values, rdf["sed"].values)
        return {
            "spec_id": spec_id, "label": label, "n_countries": int(len(rdf)),
            "early_eapc": float(100.0 * (np.exp(de["est"]) - 1.0)),
            "early_lo": float(100.0 * (np.exp(de["ci_lo"]) - 1.0)),
            "early_hi": float(100.0 * (np.exp(de["ci_hi"]) - 1.0)),
            "early_tau2": float(de["tau2"]),
            "early_I2": float(de["I2"]),
            "early_pi_lo": float(100.0 * (np.exp(de["pi_lo"]) - 1.0)),
            "early_pi_hi": float(100.0 * (np.exp(de["pi_hi"]) - 1.0)),
            "late_eapc": float(100.0 * (np.exp(dl["est"]) - 1.0)),
            "late_lo": float(100.0 * (np.exp(dl["ci_lo"]) - 1.0)),
            "late_hi": float(100.0 * (np.exp(dl["ci_hi"]) - 1.0)),
            "delta_rr_pct": float(100.0 * (np.exp(dd["est"]) - 1.0)),
            "delta_lo": float(100.0 * (np.exp(dd["ci_lo"]) - 1.0)),
            "delta_hi": float(100.0 * (np.exp(dd["ci_hi"]) - 1.0)),
            "delta_tau2": float(dd["tau2"]),
            "delta_I2": float(dd["I2"]),
            "delta_pi_lo": float(100.0 * (np.exp(dd["pi_lo"]) - 1.0)),
            "delta_pi_hi": float(100.0 * (np.exp(dd["pi_hi"]) - 1.0)),
            "delta_p": dd["pval"],
            "pct_delta_pos": float(100.0 * (rdf["db"] > 0).mean()),
        }

    all_iso = set(cs_df["iso3"].unique())
    hic_iso = {c for c in all_iso if inc_map.get(c) == "High income"}
    mic_iso = {c for c in all_iso if inc_map.get(c) in ("Upper middle income", "Lower middle income")}
    pop2m_iso = {c for c in all_iso if mean_pop.get(c, 0) >= 2_000_000}

    # Prepare 45-yr bridged df for Colorectum
    icd10_min = mort_agg.groupby("iso3")["year"].min().to_dict()
    i9_crc = icd9_agg[(icd9_agg["site"] == "Colorectum") & (icd9_agg["aidx"].between(0, 11))].copy()
    i9_crc["s10"] = i9_crc["iso3"].map(icd10_min).fillna(2050)
    i9_crc = i9_crc[(i9_crc["year"] >= 1979) & (i9_crc["year"] < i9_crc["s10"])].drop(columns=["s10"])
    i9_crc["is_icd10"] = 0
    m10_crc = mort_agg[(mort_agg["site"] == "Colorectum") & (mort_agg["aidx"].between(0, 11))].copy()
    m10_crc["is_icd10"] = 1
    crc_45 = pd.concat([i9_crc, m10_crc], ignore_index=True)

    # Also build Q1 4-site non-breast composite table (Colorectum + Pancreas + Corpus_uteri + Liver) as Spec 2!
    q1_4 = mort_agg[mort_agg["site"].isin(["Colorectum", "Pancreas", "Corpus_uteri", "Liver"])].groupby(["iso3", "year", "aidx"], as_index=False)["events"].sum()
    q1_4 = q1_4.merge(py_ref, on=["iso3", "year", "aidx"], how="inner")
    q1_4["site"] = "Q1_Composite"
    q1_4["pop_source"] = "WHO"

    mv_specs = [
        _run_spec("S01", "Primary (WHO+WB pop, 20-49 vs 50-79, 1994-2024)", mort_agg),
        _run_spec("S02", "Q1 4-Site Non-Breast Composite (CRC+Panc+UCEC+Liver)", q1_4, target_site="Q1_Composite"),
        _run_spec("S03", "Alternative Early Age Bound (25-49 vs 50-79)", mort_agg, early_range=(1, 5)),
        _run_spec("S04", "Alternative Late Age Bound (20-49 vs 50-84)", mort_agg, late_range=(6, 12)),
        _run_spec("S05", "Strict WHO mort_pop Only (Zero WB Gap-Fill)", mort_agg, pop_src_filter="WHO"),
        _run_spec("S06", "Log-Linear OLS on Segi-Doll ASMR (Joinpoint 0-JP)", mort_agg, use_wls_asr=True, w_early=SEGI_W_EARLY_20_49, w_late=SEGI_W_LATE_50_79),
        _run_spec("S07", "Log-Linear OLS on WHO 2000-2025 Standard ASMR", mort_agg, use_wls_asr=True, w_early=WHO2000_W_EARLY, w_late=WHO2000_W_LATE),
        _run_spec("S08", "Strict Pre-COVID Calendar Window (1994-2019)", mort_agg, year_min=1994, year_max=2019),
        _run_spec("S09", "Uniform Modern Calendar Window (2000-2022)", mort_agg, year_min=2000, year_max=2022),
        _run_spec("S10", "Recent 15-Year Acceleration (2008-2024)", mort_agg, year_min=2008, year_max=2024, min_yrs=10),
        _run_spec("S11", "45-Year ICD-9 BTL + ICD-10 Bridge (1979-2024)", crc_45, year_min=1979, year_max=2024, min_yrs=30, extra_dummy="is_icd10"),
        _run_spec("S12", "Large Sovereign Nations Only (Mean Pop >= 2M)", mort_agg, iso3_filter=pop2m_iso),
        _run_spec("S13", "High-Income Countries (HIC) Only", mort_agg, iso3_filter=hic_iso),
        _run_spec("S14", "Middle-Income Countries (UMIC/LMIC) Only", mort_agg, iso3_filter=mic_iso),
        _run_spec("S15", "Male-Only Stratum (CRC)", mort_long_raw, sex_filter=1),
        _run_spec("S16", "Female-Only Stratum (CRC)", mort_long_raw, sex_filter=2),
        _run_spec("S17", "WHO Region Jackknife: Excluding Americas (PAHO)", mort_agg, iso3_filter={c for c in all_iso if reg_map.get(c) != "PAHO"}),
        _run_spec("S18", "WHO Region Jackknife: Excluding Europe (EURO)", mort_agg, iso3_filter={c for c in all_iso if reg_map.get(c) != "EURO"}),
        _run_spec("S19", "WHO Region Jackknife: Excluding Western Pacific (WPRO)", mort_agg, iso3_filter={c for c in all_iso if reg_map.get(c) != "WPRO"}),
        _run_spec("S20", "Country Jackknife: Excluding United States (USA)", mort_agg, iso3_filter=all_iso - {"USA"}),
    ]
    mv_df = pd.DataFrame(mv_specs)
    mv_df.to_csv(RES_DIR / "multiverse_20specs.csv", index=False)

    # -------------------------------------------------------------------------
    # Module 5C: GLOBOCAN 2022 (v3/2024) 185-Country Global Burden Anchor
    # -------------------------------------------------------------------------
    print("[Module 5C] Computing IARC GLOBOCAN 2022 (v3/2024) 185-country early vs late burden anchor...")
    def _parse_globo(fn: str) -> pd.DataFrame:
        with gzip.open(RAW_DIR / "iarc_globocan" / fn, "rt") as f:
            d = json.load(f)
        return pd.DataFrame(d["dataset"] if isinstance(d, dict) and "dataset" in d else d)

    ge = _parse_globo("globocan_rates_early_20_49.json.gz")
    gl = _parse_globo("globocan_rates_late_50_plus.json.gz")
    def _globo_tot(df):
        if "sex" in df.columns:
            df = df[df["sex"] == 0]
        if "country_code" in df.columns:
            df = df[df["country_code"] < 900]
        # cancer_code 40 = All cancers excl. NMSC, 39 = All cancers
        cid = 40 if 40 in df["cancer_code"].values else (39 if 39 in df["cancer_code"].values else int(df["cancer_code"].max()))
        sub = df[df["cancer_code"] == cid].copy()
        inc = sub[sub["type"] == 0]
        mrt = sub[sub["type"] == 1]
        return {
            "cancer_code_used": int(cid),
            "n_countries": int(inc["country_code"].nunique()),
            "total_cases": float(inc["total"].sum()) if "total" in inc.columns else np.nan,
            "total_deaths": float(mrt["total"].sum()) if "total" in mrt.columns else np.nan,
            "median_asr_inc": float(inc["asr"].median()) if "asr" in inc.columns else np.nan,
            "median_asr_mort": float(mrt["asr"].median()) if "asr" in mrt.columns else np.nan,
        }

    globo_anchor = {
        "early_20_49": _globo_tot(ge),
        "late_50_plus": _globo_tot(gl),
    }
    # HDI coverage of our WHO 65+ mortality panel vs GLOBOCAN 185 countries
    hdi_who = meta_df[meta_df["iso3"].isin(all_iso)]["hdi_label"].value_counts().to_dict()
    globo_anchor["who_panel_hdi_distribution"] = hdi_who
    globo_anchor["who_panel_region_distribution"] = meta_df[meta_df["iso3"].isin(all_iso)]["who_region"].value_counts().to_dict()

    return {
        "covid_disruption_2020_2024": covid_out,
        "covid_r_verify_benchmark": r_covid_bench,
        "multiverse_20specs": mv_specs,
        "globocan_2022_anchor": globo_anchor,
    }


def main():
    print("=" * 80)
    print("ARTICLE 70 (P24) MASTER PAN-CANCER EPIDEMIOLOGY & OVERDIAGNOSIS PIPELINE")
    print("=" * 80)
    meta_df, who_to_iso3, m49_to_iso3 = build_country_crosswalk()
    covs = load_gho_oecd_wb_covariates()

    print("[Load] Reading WHO Mortality ICD-10 (6 parts), ICD-9 BTL, WHO Pop & WB 5-yr Pop...")
    who_pop = load_who_pop(who_to_iso3)
    wb_pop = load_wb_5yr_pop()
    pop_harm = build_harmonized_population(who_pop, wb_pop)

    mort10_wide = load_who_mortality_icd10(who_to_iso3)
    mort9_wide = load_who_mortality_icd9_btl(who_to_iso3)

    # Apply pre-specified inclusion criteria: >=15 yrs ICD-10 AND mean total population >= 500,000
    yr_cnt = mort10_wide.groupby("iso3")["year"].nunique()
    mean_pop = covs["tot_pop"][covs["tot_pop"]["year"].between(2005, 2020)].groupby("iso3")["val"].mean()
    # Fallback to WHO Pop1 if WB missing (e.g., PRI/HKG already in WB, check!)
    who_tot = pop_harm.groupby(["iso3", "year"])["tot_sex"].sum().groupby("iso3").mean()
    pop_est = mean_pop.combine_first(who_tot)

    eligible_iso3 = set(yr_cnt[yr_cnt >= 15].index) & set(pop_est[pop_est >= 500_000].index)
    print(f"[Filter] Eligible WHO Mortality nations (>=15y ICD-10 List 103/104, pop >=500k): {len(eligible_iso3)}")

    mort10_long = to_long_mort(mort10_wide, pop_harm, eligible_iso3)
    mort10_agg = aggregate_both_sexes(mort10_long)

    mort9_long = to_long_mort(mort9_wide, pop_harm, eligible_iso3)
    mort9_agg = aggregate_both_sexes(mort9_long)

    # Save country panel ledger (Table S1 foundation — strictly ages 20-79, aidx 0..11!)
    c_ledger = (
        mort10_agg[mort10_agg["aidx"].between(0, 11)].groupby("iso3", as_index=False)
        .agg(y_min=("year", "min"), y_max=("year", "max"), n_years=("year", "nunique"),
             deaths_20_79=("events", "sum"),
             wb_supp_years=("pop_source", lambda s: int((s != "WHO").sum() // max(1, 24 * 12))))
        .merge(meta_df[["iso3", "name", "who_region", "wb_income", "hdi_value", "hdi_label"]], on="iso3", how="left")
    )
    c_ledger["mean_pop_m"] = c_ledger["iso3"].map(pop_est) / 1e6
    c_ledger = c_ledger.sort_values(["who_region", "name"]).reset_index(drop=True)
    c_ledger.to_csv(RES_DIR / "country_panel_table.csv", index=False)

    print("[Load] Reading IARC CI5plus (strictly <=2017, non-overlapping constant-registry panels)...")
    ci5_mod, ci5_mod_meta = load_ci5plus_clean(m49_to_iso3, mode="modern")
    ci5_long40, ci5_l40_meta = load_ci5plus_clean(m49_to_iso3, mode="long40")
    print(f"  CI5plus modern panel: {ci5_mod_meta['iso3'].nunique()} countries | 40-yr APC panel: {ci5_l40_meta['iso3'].nunique()} countries")

    # Execute all 5 Modules!
    mod1, cs_df, site_df = run_module1_mortality(mort10_agg, meta_df, mort9_agg)

    # Coding-specificity sensitivities: Uterus C54+C55 combined vs C54-only AND Colorectum C18-C20 excl. C21 anus!
    print("[Module 1C] Running ICD-10 coding-specificity audits (Uterus C54+C55 combined & Colorectum C18-C20 excl. C21)...")
    aud_wide = load_who_mortality_icd10_coding_audit(who_to_iso3)
    aud_long = to_long_mort(aud_wide, pop_harm, eligible_iso3)
    aud_agg = aggregate_both_sexes(aud_long)
    aud_12 = aud_agg[aud_agg["aidx"].between(0, 11) & (aud_agg["py"] > 0)].copy()

    # C54 vs C55 specificity share across years (1998 vs 2022)
    c54_e = aud_12[(aud_12["site"] == "Uterus_C54_raw") & (aud_12["aidx"].between(0, 5))]
    c55_e = aud_12[(aud_12["site"] == "Uterus_C55_raw") & (aud_12["aidx"].between(0, 5))]
    tot_c54_e = float(c54_e["events"].sum())
    tot_c55_e = float(c55_e["events"].sum())
    c54_by_yr = c54_e.groupby("year")["events"].sum()
    c55_by_yr = c55_e.groupby("year")["events"].sum()
    sh_1998 = float(100.0 * c54_by_yr.get(1998, 0.0) / max(1.0, c54_by_yr.get(1998, 0.0) + c55_by_yr.get(1998, 0.0)))
    sh_2022 = float(100.0 * c54_by_yr.get(2022, 0.0) / max(1.0, c54_by_yr.get(2022, 0.0) + c55_by_yr.get(2022, 0.0)))

    coding_sens = {"c54_early_deaths": tot_c54_e, "c55_early_deaths": tot_c55_e,
                   "c55_share_of_combined_pct": float(100.0 * tot_c55_e / max(1.0, tot_c54_e + tot_c55_e)),
                   "c54_share_1998_pct": sh_1998, "c54_share_2022_pct": sh_2022}
    r_cod_rows = []
    for asite in ["Uterus_C54_C55", "Colorectum_C18_C20"]:
        sub_a = aud_12[aud_12["site"] == asite]
        rows_a = []
        for iso3, g in sub_a.groupby("iso3"):
            re_ = fit_quasipoisson_eapc(g[g["aidx"].between(0, 5)])
            rl_ = fit_quasipoisson_eapc(g[g["aidx"].between(6, 11)])
            if re_ and rl_ and re_["n_years"] >= 15 and re_["n_events"] >= 30 and rl_["n_events"] >= 100:
                rows_a.append({
                    "site": asite, "iso3": iso3,
                    "beta_early": re_["beta"], "se_early": re_["se"], "eapc_early": re_["eapc"],
                    "beta_late": rl_["beta"], "se_late": rl_["se"], "eapc_late": rl_["eapc"],
                    "delta_beta": re_["beta"] - rl_["beta"],
                    "se_delta_beta": float(np.sqrt(re_["se"] ** 2 + rl_["se"] ** 2)),
                    "events_early": re_["n_events"], "events_late": rl_["n_events"],
                })
        adf = pd.DataFrame(rows_a)
        r_cod_rows.append(adf)
        de = dersimonian_laird(adf["beta_early"].values, adf["se_early"].values)
        dl = dersimonian_laird(adf["beta_late"].values, adf["se_late"].values)
        dd = dersimonian_laird(adf["delta_beta"].values, adf["se_delta_beta"].values)
        sent = {}
        for iso in ["USA", "CAN", "GBR", "MEX", "AUS", "JPN", "BRA", "KOR", "DEU", "FRA"]:
            rr = adf[adf["iso3"] == iso]
            if len(rr) == 1:
                sent[iso] = {"early_eapc": float(rr["eapc_early"].iloc[0]), "late_eapc": float(rr["eapc_late"].iloc[0])}
        coding_sens[asite] = {
            "n_countries": int(len(adf)),
            "deaths_early_total": float(adf["events_early"].sum()),
            "deaths_late_total": float(adf["events_late"].sum()),
            "early_eapc": float(100.0 * (np.exp(de["est"]) - 1.0)),
            "early_lo": float(100.0 * (np.exp(de["ci_lo"]) - 1.0)),
            "early_hi": float(100.0 * (np.exp(de["ci_hi"]) - 1.0)),
            "early_p": float(de["pval"]),
            "late_eapc": float(100.0 * (np.exp(dl["est"]) - 1.0)),
            "delta_rr_pct": float(100.0 * (np.exp(dd["est"]) - 1.0)),
            "delta_lo": float(100.0 * (np.exp(dd["ci_lo"]) - 1.0)),
            "delta_hi": float(100.0 * (np.exp(dd["ci_hi"]) - 1.0)),
            "delta_p": float(dd["pval"]),
            "sentinels": sent,
        }
    pd.concat(r_cod_rows, ignore_index=True).to_csv(R_IN_DIR / "m1_coding_sensitivities.csv", index=False)
    mod1["coding_sensitivities"] = coding_sens

    mod2 = run_module2_apc(ci5_long40, mort10_agg, mort9_agg)
    mod3, pair_df, site_imdi_df = run_module3_imdi_oecd(ci5_mod, ci5_mod_meta, mort10_agg, covs, meta_df)
    mod4 = run_module4_ecological_metabolic(cs_df, pair_df, covs, meta_df)
    mod5 = run_module5_covid_multiverse_globocan(mort10_long, mort10_agg, mort9_agg, cs_df, meta_df, covs["tot_pop"])

    master = {
        "cohort_summary": {
            "n_who_countries": int(len(eligible_iso3)),
            "who_year_min": int(mort10_agg["year"].min()),
            "who_year_max": int(mort10_agg["year"].max()),
            "n_cancer_sites": len(CANCER_SITES),
            "n_non_breast_sites": len(CANCER_SITES) - 1,
            "n_ci5_modern_countries": int(ci5_mod_meta["iso3"].nunique()),
            "n_ci5_long40_countries": int(ci5_l40_meta["iso3"].nunique()),
            "n_paired_imdi_countries": mod3["n_paired_countries"],
            "ci5_max_year_enforced": int(ci5_mod["year"].max()),
        },
        "module1_mortality": mod1,
        "module2_apc": mod2,
        "module3_imdi_oecd": mod3,
        "module4_ecological": mod4,
        "module5_covid_multiverse_globocan": mod5,
    }
    def _sanitize_json(obj):
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        return obj

    out_json = RES_DIR / "master_results.json"
    out_json.write_text(json.dumps(_sanitize_json(master), indent=2, allow_nan=False), encoding="utf-8")

    # Print crisp executive summary!
    print("\n" + "=" * 80)
    print(f"DONE! Saved {out_json} ({out_json.stat().st_size/1024:.1f} KB)")
    print(f"Core WHO Mortality Panel: {mod1['n_countries_total']} countries ({mort10_agg['year'].min()}-{mort10_agg['year'].max()}) | "
          f"Early deaths: {mod1['total_deaths_early']:,.0f} | Late deaths: {mod1['total_deaths_late']:,.0f}")
    print("\n--- TOP DIVERGENT SITES (Module 1 Mortality, Early 20-49 vs Late 50-79) ---")
    for _, r in site_df.sort_values("delta_rr_pct", ascending=False).head(10).iterrows():
        print(f"  {r['label']:26s} (N={r['n_countries']:2d}) | Early {r['early_eapc']:+.2f}% | Late {r['late_eapc']:+.2f}% | "
              f"Delta {r['delta_rr_pct']:+.2f}%/yr (P={r['delta_p']:.2e}) | %PosΔ={r['pct_countries_delta_pos']:.0f}%")
    print("\n--- MODULE 3 PAIRED <=2017 4-QUADRANT DECOMPOSITION ---")
    for _, r in site_imdi_df.sort_values(["quadrant", "early_imdi_pp"], ascending=[True, False]).iterrows():
        print(f"  [{r['quadrant']:21s}] {r['label']:24s} (N={r['n_countries_paired']:2d}) | Inc {r['early_inc_eapc']:+.2f}% | "
              f"Mort {r['early_mort_eapc']:+.2f}% | IMDI {r['early_imdi_pp']:+.2f} pp/yr | dMIR {r['rel_delta_mir_pct']:+.1f}%")
    print("\n--- OECD CT+MRI VALIDATION ---")
    for k, v in mod3["oecd_ct_mri_validation"].items():
        print(f"  {k:24s} (N={v['n_countries']:2d}) | rho(IMDI)={v['spearman_rho_imdi']:+.3f} (P={v['spearman_p_imdi']:.4f}) | "
              f"rho(Inc)={v['spearman_rho_inc_eapc']:+.3f} (P={v['spearman_p_inc_eapc']:.4f})")
    print("\n--- MODULE 5 MULTIVERSE (20 SPECS, Colorectum / Q1) ---")
    for s in mod5["multiverse_20specs"]:
        if "delta_rr_pct" in s:
            print(f"  {s['spec_id']} {s['label'][:46]:46s} | N={s['n_countries']:2d} | Early {s['early_eapc']:+.2f}% | Late {s['late_eapc']:+.2f}% | Δ {s['delta_rr_pct']:+.2f}% [{s['delta_lo']:+.2f},{s['delta_hi']:+.2f}]")
    print("=" * 80)


if __name__ == "__main__":
    main()
