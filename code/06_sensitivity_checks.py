#!/usr/bin/env python3
"""Lightweight reproducibility & sensitivity verification checks for A70 sensitivity arbitration."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(str(Path(__file__).resolve().parents[1]))
CODE = PAPER / "_WORK/02_code"
RES = PAPER / "_WORK/03_results"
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
    out["a70_01_multiverse_reconciliation"] = mv_check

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
    out["a70_05_uterus_c54_c55_identical_65"] = {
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
    out["a70_09_apc_panels_and_sens"] = {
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
    out["a70_10_s4_missing_years"] = s4_gaps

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
    out["a70_12_quadrant_bootstrap_1000"] = {
        sid: {k: round(v / 10.0, 1) for k, v in d.items()} for sid, d in boot.items()
    }

    # A70-13: Colorectum omnibus vs individual ~1982 Wald P
    crc_apc = mr["module2_apc"]["inc_40yr_1978_2017"]["Colorectum"]
    coh82 = [c for c in crc_apc["cohort_curvature"] if abs(c["cohort_year"] - 1982.5) < 2.0][0]
    se82 = (math.log(coh82["crr_hi"]) - math.log(coh82["crr_lo"])) / (2 * 1.959964)
    z82 = math.log(coh82["crr"]) / se82
    p82 = math.erfc(abs(z82) / math.sqrt(2))
    out["a70_13_crc_crr_tests"] = {
        "omnibus_wald_chi2": crc_apc.get("cohort_wald_chi2"),
        "omnibus_wald_df": crc_apc.get("cohort_wald_df"),
        "omnibus_wald_p": crc_apc.get("cohort_wald_p"),
        "coh_1982": coh82,
        "indiv_1982_z": round(z82, 2),
        "indiv_1982_p": p82,
    }

    out_path = RES / "astra_arbitration_checks.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"WROTE {out_path}")
    print(json.dumps({
        "a70_01_S10": mv_check["S10"],
        "a70_09_inc11_iso": [x["iso3"] for x in inc11_meta],
        "a70_09_mort25_sens": mort25_sens,
        "a70_10_s4_gaps": s4_gaps,
        "a70_13_crc": out["a70_13_crc_crr_tests"],
    }, indent=2))


if __name__ == "__main__":
    main()
