#!/usr/bin/env python3
"""Sensitivity verification and empirical audit suite for early-onset vs late-onset cancer mortality and incidence analysis."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
REPO_ROOT = CODE.parent
RES = REPO_ROOT / "results" if (REPO_ROOT / "results").is_dir() else CODE.parents[1] / "_WORK/03_results"
sys.path.insert(0, str(CODE))

spec = importlib.util.spec_from_file_location("a24", str(CODE / "02_analyze_p24.py"))
a24 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a24)


def main():
    out = {}
    mr = json.loads((RES / "master_results.json").read_text())

    # 1. Load raw data identically to 02_analyze_p24.py
    meta_df, who_to_iso3, m49_to_iso3 = a24.build_country_crosswalk()
    covs = a24.load_gho_oecd_wb_covariates()
    who_pop = a24.load_who_pop(who_to_iso3)
    wb_pop = a24.load_wb_5yr_pop()
    pop_harm = a24.build_harmonized_population(who_pop, wb_pop)
    mort10_wide = a24.load_who_mortality_icd10(who_to_iso3)
    mort9_wide = a24.load_who_mortality_icd9_btl(who_to_iso3)
    ci5_mod, ci5_mod_meta = a24.load_ci5plus_clean(m49_to_iso3, mode="modern")
    ci5_long40, ci5_l40_meta = a24.load_ci5plus_clean(m49_to_iso3, mode="long40")

    cp = pd.read_csv(RES / "country_panel_table.csv")
    eligible_iso3 = set(cp["iso3"].unique())
    mort10_long = a24.to_long_mort(mort10_wide, pop_harm, eligible_iso3)
    mort10_agg = a24.aggregate_both_sexes(mort10_long)
    mort9_long = a24.to_long_mort(mort9_wide, pop_harm, eligible_iso3)
    mort9_agg = a24.aggregate_both_sexes(mort9_long)
    m12 = mort10_agg[mort10_agg["aidx"].between(0, 11) & (mort10_agg["py"] > 0)].copy()

    # A70-01: Multiverse S08/S09/S10 actual vs strict >=15y/30/100
    crc = m12[m12["site"] == "Colorectum"]
    mv_check = {}
    for sid, y0, y1, miny_act in [("S08", 1994, 2019, 12), ("S09", 2000, 2022, 12), ("S10", 2008, 2024, 10)]:
        sub = crc[crc["year"].between(y0, y1)]
        mv_check[sid] = {}
        for mode, my, me, ml in [("actual", miny_act, 25, 80), ("strict_15y_30_100", 15, 30, 100)]:
            rows, yrs_l = [], []
            for iso3, g in sub.groupby("iso3"):
                ge = g[g["aidx"].between(0, 5)]
                gl = g[g["aidx"].between(6, 11)]
                ny = int(ge["year"].nunique())
                if ny < my or ge["events"].sum() < me or gl["events"].sum() < ml:
                    continue
                re_ = a24.fit_quasipoisson_eapc(ge)
                rl_ = a24.fit_quasipoisson_eapc(gl)
                if re_ and rl_:
                    yrs_l.append(ny)
                    rows.append((iso3, re_["beta"], re_["se"], rl_["beta"], rl_["se"],
                                 re_["beta"] - rl_["beta"], math.sqrt(re_["se"] ** 2 + rl_["se"] ** 2)))
            rdf = pd.DataFrame(rows, columns=["iso3", "be", "see", "bl", "sel", "db", "sed"])
            de = a24.dersimonian_laird(rdf["be"].values, rdf["see"].values)
            dl = a24.dersimonian_laird(rdf["bl"].values, rdf["sel"].values)
            dd = a24.dersimonian_laird(rdf["db"].values, rdf["sed"].values)
            mv_check[sid][mode] = {
                "n_countries": int(len(rdf)),
                "min_yrs_rule": my,
                "min_early_deaths": me,
                "min_late_deaths": ml,
                "median_yrs": float(np.median(yrs_l)),
                "iqr_yrs": [float(np.percentile(yrs_l, 25)), float(np.percentile(yrs_l, 75))],
                "range_yrs": [int(min(yrs_l)), int(max(yrs_l))],
                "early_eapc": round(100 * (math.exp(de["est"]) - 1), 3),
                "late_eapc": round(100 * (math.exp(dl["est"]) - 1), 3),
                "delta_rr_pct": round(100 * (math.exp(dd["est"]) - 1), 3),
                "delta_lo": round(100 * (math.exp(dd["ci_lo"]) - 1), 3),
                "delta_hi": round(100 * (math.exp(dd["ci_hi"]) - 1), 3),
                "delta_p": float(dd["pval"]),
            }
    out["multiverse_reconciliation"] = mv_check

    # A70-05: Identical 65-country C54 vs C54+C55 & sentinel CIs + specificity
    cs_df = pd.read_csv(RES / "r_verify_inputs/m1_country_site_eapc.csv")
    c54_65 = set(cs_df[cs_df["site"] == "Corpus_uteri"]["iso3"].unique())
    cod_df = pd.read_csv(RES / "r_verify_inputs/m1_coding_sensitivities.csv")
    u_all = cod_df[cod_df["site"] == "Uterus_C54_C55"]
    u_65 = u_all[u_all["iso3"].isin(c54_65)]
    de65 = a24.dersimonian_laird(u_65["beta_early"].values, u_65["se_early"].values)
    dl65 = a24.dersimonian_laird(u_65["beta_late"].values, u_65["se_late"].values)
    dd65 = a24.dersimonian_laird(u_65["delta_beta"].values, u_65["se_delta_beta"].values)
    aud_wide = a24.load_who_mortality_icd10_coding_audit(who_to_iso3)
    aud_long = a24.to_long_mort(aud_wide, pop_harm, eligible_iso3)
    aud_agg = a24.aggregate_both_sexes(aud_long)
    aud_e = aud_agg[aud_agg["aidx"].between(0, 5) & (aud_agg["py"] > 0)]
    c54_cnt = aud_e[aud_e["site"] == "Uterus_C54_raw"].groupby("iso3")["events"].sum()
    c55_cnt = aud_e[aud_e["site"] == "Uterus_C55_raw"].groupby("iso3")["events"].sum()
    sent_detail = {}
    for iso in ["USA", "CAN", "GBR", "MEX", "AUS", "JPN", "BRA", "KOR", "DEU", "FRA"]:
        r = u_all[u_all["iso3"] == iso].iloc[0]
        be, se = float(r["beta_early"]), float(r["se_early"])
        db, sed = float(r["delta_beta"]), float(r["se_delta_beta"])
        a, b = float(c54_cnt.get(iso, 0.0)), float(c55_cnt.get(iso, 0.0))
        sent_detail[iso] = {
            "early_eapc": round(float(r["eapc_early"]), 2),
            "early_lo": round(100 * (math.exp(be - 1.96 * se) - 1), 2),
            "early_hi": round(100 * (math.exp(be + 1.96 * se) - 1), 2),
            "delta_pct": round(100 * (math.exp(db) - 1), 2),
            "delta_lo": round(100 * (math.exp(db - 1.96 * sed) - 1), 2),
            "delta_hi": round(100 * (math.exp(db + 1.96 * sed) - 1), 2),
            "c54_share_pct": round(100 * a / max(1.0, a + b), 1),
            "early_deaths_c54_c55": int(round(a + b)),
        }
    out["uterus_c54_c55_identical_65"] = {
        "n_countries": int(len(u_65)),
        "early_eapc": round(100 * (math.exp(de65["est"]) - 1), 2),
        "early_lo": round(100 * (math.exp(de65["ci_lo"]) - 1), 2),
        "early_hi": round(100 * (math.exp(de65["ci_hi"]) - 1), 2),
        "early_p": float(de65["pval"]),
        "late_eapc": round(100 * (math.exp(dl65["est"]) - 1), 2),
        "delta_rr_pct": round(100 * (math.exp(dd65["est"]) - 1), 2),
        "delta_lo": round(100 * (math.exp(dd65["ci_lo"]) - 1), 2),
        "delta_hi": round(100 * (math.exp(dd65["ci_hi"]) - 1), 2),
        "delta_p": float(dd65["pval"]),
        "n_all71_positive_point": int((u_all["eapc_early"] > 0).sum()),
        "n_all71_sig_positive": int(((u_all["beta_early"] - 1.96 * u_all["se_early"]) > 0).sum()),
        "sentinels": sent_detail,
    }

    # A70-09: 11 long-term CI5plus incidence panels + 25-year WHO mortality APC balanced sensitivities
    female_sites = {s["id"] for s in a24.CANCER_SITES if s["sex"] == "female"}
    male_sites = {s["id"] for s in a24.CANCER_SITES if s["sex"] == "male"}
    c40 = ci5_long40[
        ((ci5_long40["site"].isin(female_sites)) & (ci5_long40["sex"] == 2))
        | ((ci5_long40["site"].isin(male_sites)) & (ci5_long40["sex"] == 1))
        | (~ci5_long40["site"].isin(female_sites | male_sites))
    ].groupby(["iso3", "year", "site", "aidx"], as_index=False).agg(events=("cases", "sum"), py=("py", "sum"))
    p_inc_40 = [1978, 1983, 1988, 1993, 1998, 2003, 2008, 2013]
    sub_i40 = c40[(c40["site"] == "Colorectum") & (c40["aidx"].between(0, 11)) & (c40["py"] > 0)].copy()
    p_ibins = []
    for pi, ps in enumerate(p_inc_40):
        t = sub_i40[(sub_i40["year"] >= ps) & (sub_i40["year"] <= ps + 4)].copy()
        t["per_idx"] = pi
        p_ibins.append(t)
    cat_i = pd.concat(p_ibins, ignore_index=True)
    icov = cat_i.groupby("iso3")["per_idx"].nunique()
    inc11_iso = sorted(icov[icov == len(p_inc_40)].index)
    inc11_meta = ci5_l40_meta[ci5_l40_meta["iso3"].isin(inc11_iso)].sort_values("iso3").to_dict(orient="records")

    p_m25 = [2000, 2005, 2010, 2015, 2020]
    p_mbins = []
    for pi, ps in enumerate(p_m25):
        t = crc[(crc["year"] >= ps) & (crc["year"] <= ps + 4)].copy()
        t["per_idx"] = pi
        p_mbins.append(t)
    cat_m = pd.concat(p_mbins, ignore_index=True)
    mcov = cat_m.groupby("iso3")["per_idx"].nunique()
    good62 = sorted(mcov[mcov == 5].index)
    yr_per = cat_m[cat_m["iso3"].isin(good62)].groupby(["iso3", "per_idx"])["year"].nunique().unstack(fill_value=0)
    full25_iso = sorted(yr_per[(yr_per == 5).all(axis=1)].index)
    ge4_iso = sorted(yr_per[(yr_per >= 4).all(axis=1)].index)
    # Also 2000-2019 complete 20/20 yrs across 4 full periods (P0..P3)
    full20_pre = sorted(yr_per[[0, 1, 2, 3]][(yr_per[[0, 1, 2, 3]] == 5).all(axis=1)].index)

    mort25_sens = {}
    for lbl, isos, plist in [
        ("complete_25of25_2000_2024", full25_iso, p_m25),
        ("high_cov_ge4y_each_period_2000_2024", ge4_iso, p_m25),
        ("complete_20of20_2000_2019", full20_pre, p_m25[:4]),
    ]:
        sub_s = cat_m[(cat_m["iso3"].isin(isos)) & (cat_m["per_idx"] < len(plist))].copy()
        sub_s["per_mid"] = sub_s["per_idx"].map(lambda pi: plist[pi] + 2.0)
        lex = sub_s.groupby(["aidx", "per_idx", "per_mid"], as_index=False).agg(events=("events", "sum"), py=("py", "sum"))
        lex["age_idx"] = lex["aidx"]
        lex["age_band"] = lex["aidx"].map(lambda i: a24.AGE_BANDS_12[i])
        lex["age_mid"] = 22.5 + 5.0 * lex["aidx"]
        lex["cohort_mid"] = lex["per_mid"] - lex["age_mid"]
        fit = a24.fit_holford_apc(lex, ref_cohort_year=1950, step_years=5)
        ld = {d["age_band"]: [round(d["drift_pct"], 2), round(d["drift_lo"], 2), round(d["drift_hi"], 2)] for d in fit["local_drifts"]}
        mort25_sens[lbl] = {
            "n_countries": len(isos),
            "net_drift_pct": round(fit["net_drift_pct"], 2),
            "bands": {k: ld[k] for k in ["30-34", "35-39", "40-44", "45-49", "50-54"]},
        }
    out["apc_panels_and_sens"] = {
        "inc40_11_panels": inc11_meta,
        "mort25_n62_period_full5_counts": {f"{ps}-{ps+4}": int((yr_per[pi] == 5).sum()) for pi, ps in enumerate(p_m25)},
        "mort25_crc_sensitivities": mort25_sens,
    }

    # A70-10: Exact missing years in Table S4
    m_pre17 = m12[m12["year"] <= 2017]
    c_pre17 = ci5_mod[ci5_mod["year"] <= 2017]
    s4_gaps = {}
    for iso in sorted(mr["module3_imdi_oecd"]["country_windows"].keys()):
        yc = set(c_pre17[c_pre17["iso3"] == iso]["year"].unique())
        ym = set(m_pre17[m_pre17["iso3"] == iso]["year"].unique())
        yov = sorted(yc & ym)
        full = set(range(yov[0], yov[-1] + 1))
        if len(full) != len(yov):
            s4_gaps[iso] = {
                "span": f"{yov[0]}-{yov[-1]}",
                "n_years": len(yov),
                "missing_in_ci5": sorted(full - yc),
                "missing_in_who": sorted(full - ym),
            }
    out["s4_missing_years"] = s4_gaps

    # A70-12: 1000-iteration country-cluster bootstrap across ALL 24 sites
    p3 = pd.read_csv(RES / "r_verify_inputs/m3_paired_imdi.csv")
    p3e = p3[p3["band"] == "early"].copy()
    countries = sorted(p3e["iso3"].unique())
    rng = np.random.default_rng(42)
    B = 1000
    by_c = {c: p3e[p3e["iso3"] == c] for c in countries}
    boot = {s["id"]: {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 0} for s in a24.CANCER_SITES}
    for _ in range(B):
        samp = rng.choice(countries, size=len(countries), replace=True)
        bdf = pd.concat([by_c[c] for c in samp], ignore_index=True)
        for sid, se in bdf.groupby("site"):
            if len(se) < 5:
                continue
            dl_ie = a24.dersimonian_laird(se["beta_inc"].values, se["se_inc"].values)
            dl_me = a24.dersimonian_laird(se["beta_mort"].values, se["se_mort"].values)
            dl_imde = a24.dersimonian_laird(se["imdi_pp"].values, se["se_imdi_pp"].values)
            inc_e = 100.0 * (math.exp(dl_ie["est"]) - 1.0)
            mort_e = 100.0 * (math.exp(dl_me["est"]) - 1.0)
            imdi_e = dl_imde["est"]
            ds = (100.0 * inc_e / (inc_e - mort_e)) if (inc_e > 0 and mort_e < 0) else None
            if inc_e >= 1.50 and imdi_e >= 2.50 and (ds is not None) and ds >= 50.0:
                q = "Q2"
            elif inc_e > 0.50 and mort_e > -0.50:
                q = "Q1"
            elif inc_e > 0.20 and mort_e <= -0.50:
                q = "Q3"
            else:
                q = "Q4"
            boot[sid][q] += 1
    out["quadrant_bootstrap_1000"] = {
        sid: {k: round(v / 10.0, 1) for k, v in d.items()} for sid, d in boot.items()
    }

    # A70-13: Colorectum omnibus vs individual ~1982 Wald P
    crc_apc = mr["module2_apc"]["inc_40yr_1978_2017"]["Colorectum"]
    coh82 = [c for c in crc_apc["cohort_curvature"] if abs(c["cohort_year"] - 1982.5) < 2.0][0]
    se82 = (math.log(coh82["crr_hi"]) - math.log(coh82["crr_lo"])) / (2 * 1.959964)
    z82 = math.log(coh82["crr"]) / se82
    p82 = math.erfc(abs(z82) / math.sqrt(2))
    out["crc_crr_tests"] = {
        "omnibus_wald_chi2": crc_apc.get("wald_coh_curv_chi2"),
        "omnibus_wald_df": crc_apc.get("wald_coh_curv_df"),
        "omnibus_wald_p": crc_apc.get("wald_coh_curv_p"),
        "coh_1982": coh82,
        "indiv_1982_z": round(z82, 2),
        "indiv_1982_p": p82,
    }

    # =========================================================================
    # EXTENDED SENSITIVITY & EMPIRICAL AUDIT MODULE
    # =========================================================================
    import gzip
    import statsmodels.api as sm
    from scipy import stats
    import p24_stats_core as sc

    def _fit_apc_country_fe(cat_df, p_starts, ref_cohort_year=1950, step_years=5):
        df = cat_df.groupby(["iso3", "aidx", "per_idx", "per_mid"], as_index=False).agg(events=("events", "sum"), py=("py", "sum"))
        df = df[df["py"] > 0].copy()
        A = int(df["aidx"].max()) + 1
        P = len(p_starts)
        df["age_idx"] = df["aidx"]
        df["coh_idx"] = (A - 1 - df["age_idx"]) + df["per_idx"]
        df["age_mid"] = 22.5 + 5.0 * df["age_idx"]
        df["cohort_mid"] = df["per_mid"] - df["age_mid"]
        C = A + P - 1
        a_idx = df["age_idx"].values.astype(int)
        p_idx = df["per_idx"].values.astype(int)
        c_idx = df["coh_idx"].values.astype(int)
        a_lin = a_idx - (A - 1) / 2.0
        p_lin = p_idx - (P - 1) / 2.0
        Xa, _ = sc._orth_curvature_basis(a_idx, A)
        Xp, _ = sc._orth_curvature_basis(p_idx, P)
        Xc, Qc = sc._orth_curvature_basis(c_idx, C)
        isos = sorted(df["iso3"].unique())
        X_fe = np.column_stack([(df["iso3"].values == iso).astype(float) for iso in isos[1:]]) if len(isos) > 1 else np.empty((len(df), 0))
        X = np.column_stack([np.ones(len(df)), a_lin, p_lin, Xa, Xp, Xc, X_fe])
        y = df["events"].astype(float).values
        offset = np.log(df["py"].astype(float).values)
        res = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit(maxiter=150, tol=1e-10)
        mu = np.clip(res.mu, 1e-12, None)
        phi = max(1.0, float(np.sum(((y - mu) ** 2) / mu)) / max(1, len(y) - X.shape[1]))
        cov_qp = res.cov_params() * phi
        b_net = float(res.params[2]) / step_years
        se_net = float(np.sqrt(cov_qp[2, 2])) / step_years
        c_start = 3 + (A - 2) + (P - 2)
        c_end = c_start + (C - 2)
        gamma_c = res.params[c_start:c_end]
        cov_c = cov_qp[c_start:c_end, c_start:c_end]
        coh_map = df.groupby("coh_idx")["cohort_mid"].first().to_dict()
        coh_years = np.array([coh_map[i] for i in range(C)], dtype=float)
        ref_idx = int(np.argmin(np.abs(coh_years - ref_cohort_year)))
        chk82 = int(np.argmin(np.abs(coh_years - 1982.5)))
        diff82 = Qc[chk82, :] - Qc[ref_idx, :]
        lcrr82 = float(diff82 @ gamma_c)
        secrr82 = float(np.sqrt(max(0.0, float(diff82 @ cov_c @ diff82))))
        p_grid = np.arange(P, dtype=float)
        p_c = p_grid - p_grid.mean()
        w_p = p_c / float(np.sum(p_c ** 2))
        ros_drifts = {}
        for ai in range(A):
            v = np.zeros(X.shape[1], dtype=float)
            v[2] = 1.0 / step_years
            c_indices = (A - 1 - ai) + np.arange(P, dtype=int)
            v[c_start:c_end] = (w_p @ Qc[c_indices, :]) / step_years
            b = float(v @ res.params)
            se = float(np.sqrt(max(0.0, float(v @ cov_qp @ v))))
            ros_drifts[a24.AGE_BANDS_12[ai]] = [
                round(float(100.0 * (np.exp(b) - 1.0)), 2),
                round(float(100.0 * (np.exp(b - 1.96 * se) - 1.0)), 2),
                round(float(100.0 * (np.exp(b + 1.96 * se) - 1.0)), 2),
            ]
        return {
            "n_countries": len(isos),
            "phi": round(float(phi), 2),
            "net_drift_pct": round(float(100.0 * (np.exp(b_net) - 1.0)), 2),
            "net_drift_lo": round(float(100.0 * (np.exp(b_net - 1.96 * se_net) - 1.0)), 2),
            "net_drift_hi": round(float(100.0 * (np.exp(b_net + 1.96 * se_net) - 1.0)), 2),
            "crr_1982": round(float(np.exp(lcrr82)), 2),
            "crr_1982_lo": round(float(np.exp(lcrr82 - 1.96 * secrr82)), 2),
            "crr_1982_hi": round(float(np.exp(lcrr82 + 1.96 * secrr82)), 2),
            "local_drifts": ros_drifts,
        }

    # Audit 1: Rosenberg joint QR-APC vs age-stratified QP cross-check summary (40y Pancreas 30-34, 40y CRC, 25y CRC, 45y CRC)
    ros_cmp = {}
    for ser_lbl, src in [
        ("inc40_Colorectum", mr["module2_apc"]["inc_40yr_1978_2017"]["Colorectum"]),
        ("inc40_Pancreas", mr["module2_apc"]["inc_40yr_1978_2017"]["Pancreas"]),
        ("mort25_Colorectum", mr["module2_apc"]["mort_25yr_2000_2024"]["Colorectum"]),
        ("mort45_Colorectum", mr["module2_apc"]["mort_45yr_1980_2024"]["Colorectum"]),
    ]:
        rmap = {d["age_band"]: [round(d["drift_pct"], 2), round(d["drift_lo"], 2), round(d["drift_hi"], 2)] for d in src["local_drifts"]}
        smap = {d["age_band"]: [round(d["drift_pct"], 2), round(d["drift_lo"], 2), round(d["drift_hi"], 2)] for d in src.get("local_drifts_stratified_qp", [])}
        ros_cmp[ser_lbl] = {"rosenberg_joint_qr_apc": rmap, "age_stratified_qp": smap}
    out["rosenberg_vs_stratified_audit"] = ros_cmp

    # Audit 2: 25y WHO Mortality CRC Country-FE + Leave-USA-Out & 40y CI5plus CRC Country-FE + Leave-One-Panel-Out
    cat_m25_good = cat_m[cat_m["iso3"].isin(good62)].copy()
    cat_m25_good["per_mid"] = cat_m25_good["per_idx"].map(lambda pi: p_m25[pi] + 2.0)
    fe_m25_all = _fit_apc_country_fe(cat_m25_good, p_m25)
    cat_m25_nousa = cat_m25_good[cat_m25_good["iso3"] != "USA"].copy()
    fe_m25_nousa = _fit_apc_country_fe(cat_m25_nousa, p_m25)
    lex_m25_nousa = cat_m25_nousa.groupby(["aidx", "per_idx", "per_mid"], as_index=False).agg(events=("events", "sum"), py=("py", "sum"))
    lex_m25_nousa["age_idx"] = lex_m25_nousa["aidx"]
    lex_m25_nousa["age_band"] = lex_m25_nousa["aidx"].map(lambda i: a24.AGE_BANDS_12[i])
    lex_m25_nousa["age_mid"] = 22.5 + 5.0 * lex_m25_nousa["aidx"]
    lex_m25_nousa["cohort_mid"] = lex_m25_nousa["per_mid"] - lex_m25_nousa["age_mid"]
    fit_m25_nousa_pool = a24.fit_holford_apc(lex_m25_nousa, ref_cohort_year=1950, step_years=5)

    cat_i40_good = cat_i[cat_i["iso3"].isin(inc11_iso)].copy()
    cat_i40_good["per_mid"] = cat_i40_good["per_idx"].map(lambda pi: p_inc_40[pi] + 2.0)
    fe_i40_crc = _fit_apc_country_fe(cat_i40_good, p_inc_40)
    lopo_40 = {}
    for drop_iso in inc11_iso:
        sub_l = cat_i40_good[cat_i40_good["iso3"] != drop_iso]
        lx = sub_l.groupby(["aidx", "per_idx", "per_mid"], as_index=False).agg(events=("events", "sum"), py=("py", "sum"))
        lx["age_idx"] = lx["aidx"]
        lx["age_band"] = lx["aidx"].map(lambda i: a24.AGE_BANDS_12[i])
        lx["age_mid"] = 22.5 + 5.0 * lx["aidx"]
        lx["cohort_mid"] = lx["per_mid"] - lx["age_mid"]
        fl = a24.fit_holford_apc(lx, ref_cohort_year=1950, step_years=5)
        c82 = [c for c in fl["cohort_curvature"] if abs(c["cohort_year"] - 1982.5) < 2.0][0]
        lopo_40[drop_iso] = {
            "net_drift_pct": round(fl["net_drift_pct"], 2),
            "crr_1982": round(c82["crr"], 4),
            "crr_1982_lo": round(c82["crr_lo"], 4),
            "crr_1982_hi": round(c82["crr_hi"], 4),
            "mean_local_20_49": round(float(np.mean([d["drift_pct"] for d in fl["local_drifts"] if d["age_idx"] <= 5])), 2),
        }
    out["apc_country_fe_and_lopo"] = {
        "mort25_crc_country_fe_n62": fe_m25_all,
        "mort25_crc_country_fe_leave_usa_n61": fe_m25_nousa,
        "mort25_crc_pooled_leave_usa_n61": {
            "n_countries": 61,
            "net_drift_pct": round(fit_m25_nousa_pool["net_drift_pct"], 2),
            "local_drifts": {d["age_band"]: [round(d["drift_pct"], 2), round(d["drift_lo"], 2), round(d["drift_hi"], 2)] for d in fit_m25_nousa_pool["local_drifts"]},
        },
        "inc40_crc_country_fe_n11": fe_i40_crc,
        "inc40_crc_leave_one_panel_out": lopo_40,
        "inc40_crc_lopo_crr_range": [min(v["crr_1982"] for v in lopo_40.values()), max(v["crr_1982"] for v in lopo_40.values())],
    }

    # Audit 3: GLOBOCAN 2024 exact coverage % of our 75 populations (overall + by WHO region)
    RAW = PAPER / "_WORK/01_raw_data"
    with gzip.open(RAW / "iarc_globocan/globocan_populations.json.gz", "rt") as f:
        gpops = pd.DataFrame(json.load(f))
    gpops = gpops[gpops["country_code"] < 900].copy()
    globo_cov = {}
    for fn, lbl in [("globocan_rates_early_20_49.json.gz", "early_20_49"), ("globocan_rates_late_50_plus.json.gz", "late_50_plus")]:
        with gzip.open(RAW / "iarc_globocan" / fn, "rt") as f:
            gd = pd.DataFrame(json.load(f)["dataset"])
        gd = gd[(gd["sex"] == 0) & (gd["country_code"] < 900) & (gd["cancer_code"] == 40)].copy()
        gd = gd.merge(gpops[["country_code", "country_iso3", "who_region"]], on="country_code", how="left")
        gd["in_75"] = gd["country_iso3"].isin(eligible_iso3)
        sub_out = {}
        for tcode, tlbl in [(0, "cases"), (1, "deaths")]:
            gdt = gd[gd["type"] == tcode]
            tot_all = float(gdt["total"].sum())
            tot_75 = float(gdt.loc[gdt["in_75"], "total"].sum())
            by_reg = {}
            for reg, rg in gdt.groupby("who_region"):
                rt, r75 = float(rg["total"].sum()), float(rg.loc[rg["in_75"], "total"].sum())
                by_reg[reg] = {"n_75": int(rg["in_75"].sum()), "n_global": int(len(rg)),
                               "val_75": round(r75), "val_global": round(rt),
                               "pct": round(100.0 * r75 / max(1.0, rt), 1)}
            sub_out[tlbl] = {"n_matched": int(gdt["in_75"].sum()), "val_75": round(tot_75),
                             "val_global": round(tot_all), "pct": round(100.0 * tot_75 / max(1.0, tot_all), 1),
                             "by_who_region": by_reg}
        globo_cov[lbl] = sub_out
    globo_cov["unmatched_iso3_in_globocan"] = sorted(eligible_iso3 - set(gpops["country_iso3"].dropna().unique()))
    out["globocan2024_coverage"] = globo_cov

    # Audit 4: Death-weighted & Population-weighted global pooling sensitivity + DL tau2/I2/95% PI
    py_tot = m12[m12["site"] == "Colorectum"][["iso3", "year", "aidx", "py"]].drop_duplicates(["iso3", "year", "aidx"])
    mean_pop = covs["tot_pop"][covs["tot_pop"]["year"].between(2005, 2020)].groupby("iso3")["val"].mean().to_dict()
    who_tot_pop = pop_harm.groupby(["iso3", "year"])["tot_sex"].sum().groupby("iso3").mean().to_dict()
    for k_p, v_p in who_tot_pop.items():
        if k_p not in mean_pop:
            mean_pop[k_p] = v_p

    def _wmean_ci(yi, sei, wi):
        w = wi / np.sum(wi)
        est = float(np.sum(w * yi))
        var_rob = float(np.sum((w ** 2) * ((yi - est) ** 2 + sei ** 2)))
        se = math.sqrt(var_rob)
        p = float(2.0 * stats.norm.sf(abs(est / se))) if se > 0 else np.nan
        return {
            "eapc": round(100.0 * (math.exp(est) - 1.0), 2),
            "lo": round(100.0 * (math.exp(est - 1.96 * se) - 1.0), 2),
            "hi": round(100.0 * (math.exp(est + 1.96 * se) - 1.0), 2),
            "pval": p,
        }

    wt_sens = {}
    for tlbl, excl in [("All_24", set()), ("Non_Breast_23", {"Breast"}), ("Colorectum", None)]:
        if excl is None:
            df_s = cs_df[cs_df["site"] == "Colorectum"].copy().rename(
                columns={"beta_early": "be", "se_early": "see", "beta_late": "bl", "se_late": "sel",
                         "delta_beta": "db", "se_delta_beta": "sed", "events_early": "ev_e", "events_late": "ev_l"}
            )
        else:
            sub_m = m12[~m12["site"].isin(excl)].groupby(["iso3", "year", "aidx"], as_index=False)["events"].sum()
            sub_m = sub_m.merge(py_tot, on=["iso3", "year", "aidx"], how="inner")
            crows = []
            for iso3, g in sub_m.groupby("iso3"):
                re_ = sc.fit_quasipoisson_eapc(g[g["aidx"].between(0, 5)])
                rl_ = sc.fit_quasipoisson_eapc(g[g["aidx"].between(6, 11)])
                if re_ and rl_ and re_["n_years"] >= 15 and re_["n_events"] >= 100:
                    crows.append({"iso3": iso3, "be": re_["beta"], "see": re_["se"], "bl": rl_["beta"], "sel": rl_["se"],
                                  "db": re_["beta"] - rl_["beta"], "sed": math.sqrt(re_["se"] ** 2 + rl_["se"] ** 2),
                                  "ev_e": re_["n_events"], "ev_l": rl_["n_events"]})
            df_s = pd.DataFrame(crows)
        df_s["tot_d"] = df_s["ev_e"] + df_s["ev_l"]
        df_s["pop"] = df_s["iso3"].map(mean_pop)
        dl_e = sc.dersimonian_laird(df_s["be"].values, df_s["see"].values)
        dl_l = sc.dersimonian_laird(df_s["bl"].values, df_s["sel"].values)
        dl_d = sc.dersimonian_laird(df_s["db"].values, df_s["sed"].values)
        b2p = lambda v: round(100.0 * (math.exp(v) - 1.0), 2)
        wt_sens[tlbl] = {
            "n_countries": int(len(df_s)),
            "dl": {
                "early_eapc": b2p(dl_e["est"]), "early_ci": [b2p(dl_e["ci_lo"]), b2p(dl_e["ci_hi"])],
                "early_tau2": dl_e["tau2"], "early_I2": round(dl_e["I2"], 1), "early_pi": [b2p(dl_e["pi_lo"]), b2p(dl_e["pi_hi"])],
                "late_eapc": b2p(dl_l["est"]), "late_ci": [b2p(dl_l["ci_lo"]), b2p(dl_l["ci_hi"])],
                "late_tau2": dl_l["tau2"], "late_I2": round(dl_l["I2"], 1), "late_pi": [b2p(dl_l["pi_lo"]), b2p(dl_l["pi_hi"])],
                "delta_rr": b2p(dl_d["est"]), "delta_ci": [b2p(dl_d["ci_lo"]), b2p(dl_d["ci_hi"])],
                "delta_tau2": dl_d["tau2"], "delta_I2": round(dl_d["I2"], 1), "delta_pi": [b2p(dl_d["pi_lo"]), b2p(dl_d["pi_hi"])],
                "delta_p": dl_d["pval"],
            },
            "early_death_weighted": {
                "early": _wmean_ci(df_s["be"].values, df_s["see"].values, df_s["ev_e"].values),
                "late": _wmean_ci(df_s["bl"].values, df_s["sel"].values, df_s["ev_e"].values),
                "delta": _wmean_ci(df_s["db"].values, df_s["sed"].values, df_s["ev_e"].values),
            },
            "total_death_weighted": {
                "early": _wmean_ci(df_s["be"].values, df_s["see"].values, df_s["tot_d"].values),
                "late": _wmean_ci(df_s["bl"].values, df_s["sel"].values, df_s["tot_d"].values),
                "delta": _wmean_ci(df_s["db"].values, df_s["sed"].values, df_s["tot_d"].values),
            },
            "population_weighted": {
                "early": _wmean_ci(df_s["be"].values, df_s["see"].values, df_s["pop"].values),
                "late": _wmean_ci(df_s["bl"].values, df_s["sel"].values, df_s["pop"].values),
                "delta": _wmean_ci(df_s["db"].values, df_s["sed"].values, df_s["pop"].values),
            },
        }
    out["weighted_global_sens_and_pi"] = wt_sens

    # Audit 5: C54 Coding Completeness Regression (quantifying coding reallocation in 65 C54-eligible populations)
    c54_cs = cs_df[cs_df["site"] == "Corpus_uteri"][["iso3", "eapc_early", "events_early"]].copy()
    c54_rows = []
    for iso, g in aud_e[aud_e["site"].isin(["Uterus_C54_raw", "Uterus_C55_raw"])].groupby("iso3"):
        piv = g.pivot_table(index="year", columns="site", values="events", aggfunc="sum", fill_value=0.0)
        if "Uterus_C54_raw" not in piv.columns:
            piv["Uterus_C54_raw"] = 0.0
        if "Uterus_C55_raw" not in piv.columns:
            piv["Uterus_C55_raw"] = 0.0
        piv = piv.sort_index()
        yrs = piv.index.values
        if len(yrs) < 15:
            continue
        y0, y1 = yrs[:5], yrs[-5:]
        s0 = piv.loc[y0, "Uterus_C54_raw"].sum() / max(1.0, piv.loc[y0, ["Uterus_C54_raw", "Uterus_C55_raw"]].sum().sum())
        s1 = piv.loc[y1, "Uterus_C54_raw"].sum() / max(1.0, piv.loc[y1, ["Uterus_C54_raw", "Uterus_C55_raw"]].sum().sum())
        tot_u = float(piv[["Uterus_C54_raw", "Uterus_C55_raw"]].sum().sum())
        span = float(yrs[-1] - yrs[0])
        c54_rows.append({"iso3": iso, "delta_sh_pp": 100.0 * (s1 - s0), "delta_sh_pp_yr": 100.0 * (s1 - s0) / max(1.0, span), "tot_u_deaths": tot_u})
    c54_reg = pd.DataFrame(c54_rows).merge(c54_cs, on="iso3", how="inner").merge(
        u_all[["iso3", "eapc_early"]].rename(columns={"eapc_early": "eapc_c54_c55"}), on="iso3", how="left"
    )
    X_c54 = sm.add_constant(c54_reg["delta_sh_pp_yr"])
    wls_c54 = sm.WLS(c54_reg["eapc_early"], X_c54, weights=c54_reg["tot_u_deaths"]).fit(cov_type="HC3")
    ols_c54 = sm.OLS(c54_reg["eapc_early"], X_c54).fit(cov_type="HC3")
    rho_c54, prho_c54 = stats.spearmanr(c54_reg["delta_sh_pp_yr"], c54_reg["eapc_early"])
    sub_u = c54_reg.dropna(subset=["eapc_c54_c55"])
    wls_u_ctrl = sm.WLS(sub_u["eapc_c54_c55"], sm.add_constant(sub_u["delta_sh_pp_yr"]), weights=sub_u["tot_u_deaths"]).fit(cov_type="HC3")
    out["c54_coding_regression"] = {
        "n_countries": int(len(c54_reg)),
        "wls_beta_per_pp_yr": round(float(wls_c54.params["delta_sh_pp_yr"]), 3),
        "wls_se": round(float(wls_c54.bse["delta_sh_pp_yr"]), 3),
        "wls_p": float(wls_c54.pvalues["delta_sh_pp_yr"]),
        "wls_r2": round(float(wls_c54.rsquared), 3),
        "ols_beta_per_pp_yr": round(float(ols_c54.params["delta_sh_pp_yr"]), 3),
        "ols_p": float(ols_c54.pvalues["delta_sh_pp_yr"]),
        "ols_r2": round(float(ols_c54.rsquared), 3),
        "spearman_rho": round(float(rho_c54), 3),
        "spearman_p": float(prho_c54),
        "pooled_c54_c55_control_wls_beta": round(float(wls_u_ctrl.params["delta_sh_pp_yr"]), 3),
        "pooled_c54_c55_control_wls_p": float(wls_u_ctrl.pvalues["delta_sh_pp_yr"]),
        "pooled_c54_c55_control_r2": round(float(wls_u_ctrl.rsquared), 3),
    }

    # Audit 6: Formal Piecewise / Joinpoint Breakpoint Test for Colorectum (2008 acceleration verification)
    yr_cov_crc = crc[crc["year"].between(2000, 2023)].groupby("iso3")["year"].nunique()
    bal_crc_iso = sorted(yr_cov_crc[yr_cov_crc >= 22].index)
    jp_out = {}
    for panel_lbl, df_p, y_lo, y_hi in [
        ("full_75_1994_2024", crc, 1994, 2024),
        ("balanced_n58_2000_2023", crc[crc["iso3"].isin(bal_crc_iso) & crc["year"].between(2000, 2023)], 2000, 2023),
    ]:
        agg = df_p.groupby(["year", "aidx"], as_index=False).agg(events=("events", "sum"), py=("py", "sum"))
        rows_y = []
        for yr, yg in agg.groupby("year"):
            s = yg.set_index("aidx")
            ae = sc.compute_direct_asr(
                np.array([s.loc[a, "events"] if a in s.index else 0.0 for a in range(6)]),
                np.array([s.loc[a, "py"] if a in s.index else 0.0 for a in range(6)]),
                a24.SEGI_W_EARLY_20_49,
            )
            al = sc.compute_direct_asr(
                np.array([s.loc[a, "events"] if a in s.index else 0.0 for a in range(6, 12)]),
                np.array([s.loc[a, "py"] if a in s.index else 0.0 for a in range(6, 12)]),
                a24.SEGI_W_LATE_50_79,
            )
            rows_y.append({"year": int(yr), "log_ratio": math.log(ae / al)})
        ydf = pd.DataFrame(rows_y).sort_values("year")
        t = ydf["year"].values.astype(float)
        y_rat = ydf["log_ratio"].values
        m0 = sm.OLS(y_rat, sm.add_constant(t)).fit()
        best_k, best_sse, best_m = None, 1e99, None
        for k_c in range(max(y_lo + 4, 2000), min(y_hi - 4, 2018) + 1):
            mk = sm.OLS(y_rat, np.column_stack([np.ones(len(t)), t, np.maximum(0.0, t - k_c)])).fit()
            if mk.ssr < best_sse:
                best_sse, best_k, best_m = mk.ssr, k_c, mk
        f_best = float(((m0.ssr - best_m.ssr) / 1.0) / (best_m.ssr / (len(t) - 3)))
        m08 = sm.OLS(y_rat, np.column_stack([np.ones(len(t)), t, np.maximum(0.0, t - 2008)])).fit()
        f_08 = float(((m0.ssr - m08.ssr) / 1.0) / (m08.ssr / (len(t) - 3)))
        jp_out[panel_lbl] = {
            "n_countries": int(df_p["iso3"].nunique()),
            "optimal_knot": int(best_k),
            "optimal_pre_pct": round(100.0 * (math.exp(best_m.params[1]) - 1.0), 2),
            "optimal_post_pct": round(100.0 * (math.exp(best_m.params[1] + best_m.params[2]) - 1.0), 2),
            "optimal_F": round(f_best, 2),
            "optimal_P": float(stats.f.sf(f_best, 1, len(t) - 3)),
            "k2008_pre_pct": round(100.0 * (math.exp(m08.params[1]) - 1.0), 2),
            "k2008_post_pct": round(100.0 * (math.exp(m08.params[1] + m08.params[2]) - 1.0), 2),
            "k2008_F": round(f_08, 2),
            "k2008_P": float(stats.f.sf(f_08, 1, len(t) - 3)),
        }
    pw_dl = {}
    for k_c in [2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012]:
        c_rows = []
        for iso3, g in crc.groupby("iso3"):
            ge = g[g["aidx"].between(0, 5)].copy()
            gl = g[g["aidx"].between(6, 11)].copy()
            if (ge["year"] < k_c).sum() < 18 or (ge["year"] >= k_c).sum() < 18:
                continue
            def _fpw(df_b):
                ages = sorted(df_b["aidx"].unique())
                tv = df_b["year"].values.astype(float) - k_c
                hg = np.maximum(0.0, tv)
                X = np.column_stack([np.ones(len(df_b))] + [(df_b["aidx"].values == a).astype(float) for a in ages[1:]] + [tv, hg])
                y = df_b["events"].values.astype(float)
                off = np.log(df_b["py"].values.astype(float))
                try:
                    r = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(maxiter=80)
                    if not r.converged:
                        return None
                    mu = np.clip(r.mu, 1e-12, None)
                    phi = max(1.0, float(np.sum(((y - mu) ** 2) / mu)) / max(1, len(y) - X.shape[1]))
                    cov = r.cov_params() * phi
                    b1, bchg = float(r.params[-2]), float(r.params[-1])
                    return (b1, math.sqrt(cov[-2, -2]), b1 + bchg, math.sqrt(cov[-2, -2] + cov[-1, -1] + 2 * cov[-2, -1]), bchg, math.sqrt(cov[-1, -1]))
                except Exception:
                    return None
            fe_, fl_ = _fpw(ge), _fpw(gl)
            if fe_ and fl_:
                c_rows.append((fe_[0] - fl_[0], math.sqrt(fe_[1] ** 2 + fl_[1] ** 2),
                               fe_[2] - fl_[2], math.sqrt(fe_[3] ** 2 + fl_[3] ** 2),
                               fe_[4] - fl_[4], math.sqrt(fe_[5] ** 2 + fl_[5] ** 2)))
        arr = np.array(c_rows)
        dpre = sc.dersimonian_laird(arr[:, 0], arr[:, 1])
        dpst = sc.dersimonian_laird(arr[:, 2], arr[:, 3])
        dchg = sc.dersimonian_laird(arr[:, 4], arr[:, 5])
        b2p = lambda v: round(100.0 * (math.exp(v) - 1.0), 2)
        pw_dl[str(k_c)] = {
            "n_countries": int(len(arr)),
            "pre_delta_pct": b2p(dpre["est"]),
            "post_delta_pct": b2p(dpst["est"]),
            "slope_change_pct": b2p(dchg["est"]),
            "slope_change_lo": b2p(dchg["ci_lo"]),
            "slope_change_hi": b2p(dchg["ci_hi"]),
            "z": round(float(dchg["est"] / dchg["se"]), 2),
            "pval": float(dchg["pval"]),
        }
    out["crc_joinpoint_2008"] = {"aggregate_log_ratio": jp_out, "country_level_piecewise_dl": pw_dl}

    # Audit 7: Protocol vs Revised Quadrant Classifier Switching Sensitivity
    q_switch = []
    for s in mr["module3_imdi_oecd"]["sites"]:
        inc, mort, imdi, ds = s["early_inc_eapc"], s["early_mort_eapc"], s["early_imdi_pp"], s["diag_share_pct"]
        if inc <= 0:
            q_orig = "Q4"
        elif mort > -0.25:
            q_orig = "Q1"
        elif inc > 1.0 and imdi > 1.5 and mort <= 0:
            q_orig = "Q2"
        else:
            q_orig = "Q3"
        q_final = s["quadrant"].split("_")[0]
        q_switch.append({"site": s["site"], "protocol_q": q_orig, "revised_q": q_final, "switched": q_orig != q_final,
                         "inc": round(inc, 2), "mort": round(mort, 2), "imdi": round(imdi, 2),
                         "inc_share": round(ds, 1) if ds is not None else None})
    out["protocol_vs_revised_quadrants"] = q_switch

    # Audit 8: Exact 75-Country Internal Missing ICD-10 Years
    gaps75 = {}
    for _, r in cp.iterrows():
        iso = r["iso3"]
        yrs = sorted(m12[m12["iso3"] == iso]["year"].unique())
        miss = sorted(set(range(yrs[0], yrs[-1] + 1)) - set(yrs))
        gaps75[iso] = {"span": f"{yrs[0]}-{yrs[-1]}", "n_years": len(yrs), "missing_years": [int(x) for x in miss]}
    out["country_missing_years_75"] = gaps75

    # Audit 9: Formal independent verification of Oesophagus (C15) vs Lip, oral cavity & pharynx (C00-C14)
    oral_oeso = {}
    for s in mr["module1_mortality"]["sites"]:
        if s["site"] in ("Oesophagus", "Oral_pharynx"):
            oral_oeso[s["site"]] = {
                "label": s["label"],
                "icd10": s["icd10"],
                "n_countries": s["n_countries"],
                "deaths_early_total": int(round(s["deaths_early_total"])),
                "early_eapc_4dp": round(s["early_eapc"], 4),
                "early_lo_4dp": round(s["early_lo"], 4),
                "early_hi_4dp": round(s["early_hi"], 4),
                "late_eapc_4dp": round(s["late_eapc"], 4),
                "delta_rr_pct_4dp": round(s["delta_rr_pct"], 4),
                "early_tau2": s["early_tau2"],
                "early_I2": round(s["early_I2"], 2),
            }
    out["oral_vs_oesophagus_verification"] = oral_oeso

    out_path = RES / "sensitivity_audits.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"WROTE {out_path}")
    print(json.dumps({
        "mort25_sens": mort25_sens,
        "mort25_fe_n62": {k: fe_m25_all["local_drifts"][k] for k in ["30-34", "35-39", "40-44", "45-49", "50-54"]},
        "inc40_lopo_range": out["apc_country_fe_and_lopo"]["inc40_crc_lopo_crr_range"],
        "c54_reg": out["c54_coding_regression"],
        "jp_2008": out["crc_joinpoint_2008"]["country_level_piecewise_dl"]["2008"],
    }, indent=2))


if __name__ == "__main__":
    main()
