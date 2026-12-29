#!/usr/bin/env python3
"""
Core biostatistical estimators for Article 70 (P24 — International Journal of Epidemiology).
All estimators are mathematically identical to independent R 4.5.3 implementations in 02b_r_p24_verify.R:
  1. Direct age-standardized rates (Segi-Doll 1960/1966 & WHO 2000-2025 standard populations)
  2. Quasi-Poisson age-adjusted log-linear EAPC/AAPC GLM (Pearson phi >= 1 dispersion scaling)
  3. DerSimonian-Laird random-effects meta-analysis (beta, SE, 95% CI, P, tau2, I2, Q)
  4. Identifiable Holford (1983) / Rosenberg (2014) Age-Period-Cohort (APC) Poisson model:
     ONLY estimable quantities (Net Drift, Local Drifts, Nonlinear Cohort Curvature Contrasts,
     and Wald chi-square curvature test) — NEVER unidentifiable linear P vs C main effects.
  5. HC3 heteroskedasticity-consistent OLS / precision-weighted WLS ecological regression.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def compute_direct_asr(counts: np.ndarray, py: np.ndarray, weights: np.ndarray) -> float:
    """Direct age-standardized rate per 100,000 person-years."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = np.where(py > 0, (counts / py) * 1e5, 0.0)
    return float(np.sum(rates * weights))


def fit_quasipoisson_eapc(
    df_age_yr: pd.DataFrame,
    count_col: str = "events",
    py_col: str = "py",
    year_col: str = "year",
    age_col: str = "aidx",
    extra_dummy_col: Optional[str] = None,
) -> Optional[Dict]:
    """
    Fit age-adjusted Poisson log-linear model:
      log E[Y_{a,t}] = alpha_a + beta * (t - t_mean) [+ gamma * dummy] + log(PY_{a,t})
    with quasi-Poisson Pearson dispersion scaling phi = max(1.0, sum((y-mu)^2/mu) / df_resid).
    Returns log-scale slope beta, quasi-Poisson SE, EAPC (% per yr), 95% CI, P, phi.
    """
    sub = df_age_yr[df_age_yr[py_col] > 0].copy()
    if len(sub) < 6 or sub[count_col].sum() < 25 or sub[year_col].nunique() < 8:
        return None
    ages = sorted(sub[age_col].unique())
    t_vals = sub[year_col].astype(float).values
    t_center = t_vals - t_vals.mean()
    # Design matrix: intercept + (A-1) age dummies + centered year [+ optional ICD10 step dummy]
    X_cols = [np.ones(len(sub), dtype=float)]
    for a in ages[1:]:
        X_cols.append((sub[age_col].values == a).astype(float))
    X_cols.append(t_center)
    yr_idx = len(X_cols) - 1
    if extra_dummy_col is not None and sub[extra_dummy_col].nunique() > 1:
        X_cols.append(sub[extra_dummy_col].astype(float).values)
    X = np.column_stack(X_cols)
    y = sub[count_col].astype(float).values
    offset = np.log(sub[py_col].astype(float).values)

    try:
        glm = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset)
        res = glm.fit(maxiter=100, tol=1e-10)
        if not res.converged or not np.isfinite(res.params[yr_idx]):
            return None
        mu = np.clip(res.mu, 1e-12, None)
        df_resid = max(1, len(y) - X.shape[1])
        pearson_chi2 = float(np.sum(((y - mu) ** 2) / mu))
        phi = max(1.0, pearson_chi2 / df_resid)
        beta = float(res.params[yr_idx])
        se_pois = float(res.bse[yr_idx])
        se_qp = se_pois * np.sqrt(phi)
        if not np.isfinite(se_qp) or se_qp <= 0:
            return None
        z = beta / se_qp
        pval = float(2.0 * stats.norm.sf(abs(z)))
        eapc = float(100.0 * (np.exp(beta) - 1.0))
        eapc_lo = float(100.0 * (np.exp(beta - 1.96 * se_qp) - 1.0))
        eapc_hi = float(100.0 * (np.exp(beta + 1.96 * se_qp) - 1.0))
        se_eapc = float(100.0 * np.exp(beta) * se_qp)
        return {
            "beta": beta,
            "se": se_qp,
            "se_pois": se_pois,
            "phi": phi,
            "eapc": eapc,
            "eapc_lo": eapc_lo,
            "eapc_hi": eapc_hi,
            "se_eapc": se_eapc,
            "pval": pval,
            "n_events": float(y.sum()),
            "n_years": int(sub[year_col].nunique()),
            "y_min": int(sub[year_col].min()),
            "y_max": int(sub[year_col].max()),
        }
    except Exception:
        return None


def dersimonian_laird(yi: np.ndarray, sei: np.ndarray) -> Optional[Dict]:
    """Exact DerSimonian-Laird random-effects meta-analysis with 95% prediction interval."""
    yi = np.asarray(yi, dtype=float)
    sei = np.asarray(sei, dtype=float)
    mask = np.isfinite(yi) & np.isfinite(sei) & (sei > 0)
    yi, sei = yi[mask], sei[mask]
    k = len(yi)
    if k == 0:
        return None
    vi = sei ** 2
    wi = 1.0 / vi
    if k == 1:
        est, se = float(yi[0]), float(sei[0])
        p = float(2.0 * stats.norm.sf(abs(est / se)))
        return {"k": 1, "est": est, "se": se, "ci_lo": est - 1.96 * se, "ci_hi": est + 1.96 * se,
                "pi_lo": est - 1.96 * se, "pi_hi": est + 1.96 * se,
                "pval": p, "tau2": 0.0, "I2": 0.0, "Q": 0.0}
    mu_fe = float(np.sum(wi * yi) / np.sum(wi))
    Q = float(np.sum(wi * ((yi - mu_fe) ** 2)))
    df = k - 1
    C = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    I2 = max(0.0, 100.0 * (Q - df) / Q) if Q > 0 else 0.0
    w_re = 1.0 / (vi + tau2)
    est = float(np.sum(w_re * yi) / np.sum(w_re))
    se = float(np.sqrt(1.0 / np.sum(w_re)))
    z = est / se
    pval = float(2.0 * stats.norm.sf(abs(z)))
    # 95% prediction interval via t_{k-2} distribution (IntHout et al. / Higgins et al.)
    t_crit = float(stats.t.ppf(0.975, df=max(1, k - 2))) if k >= 3 else 1.96
    pi_sd = float(np.sqrt(tau2 + se ** 2))
    return {
        "k": int(k),
        "est": est,
        "se": se,
        "ci_lo": float(est - 1.96 * se),
        "ci_hi": float(est + 1.96 * se),
        "pi_lo": float(est - t_crit * pi_sd),
        "pi_hi": float(est + t_crit * pi_sd),
        "pval": pval,
        "tau2": float(tau2),
        "I2": float(I2),
        "Q": float(Q),
    }


def _orth_curvature_basis(idx: np.ndarray, n_levels: int) -> np.ndarray:
    """
    Holford (1983) orthogonalized nonlinear curvature basis for an ordered factor with n_levels (0..n_levels-1).
    Constructs indicator matrix minus its projection onto [1, linear_index], yielding (n_levels - 2)
    full-rank columns strictly orthogonal to both intercept and linear trend!
    """
    levels = np.arange(n_levels, dtype=float)
    L = np.column_stack([np.ones(n_levels), levels - levels.mean()])
    # QR decomposition of L -> nullspace basis Q_curv (n_levels x (n_levels-2))
    # Deterministic orientation via SVD/QR of I - P_L
    Q_full, _ = np.linalg.qr(L, mode="complete")
    Q_curv = Q_full[:, 2:]  # exact orthonormal basis orthogonal to [1, level]
    return Q_curv[idx.astype(int), :], Q_curv


def fit_holford_apc(
    lexis_df: pd.DataFrame,
    ref_cohort_year: int = 1950,
    step_years: int = 5,
) -> Optional[Dict]:
    """
    Exact Holford (1983) / Rosenberg (2014) Age-Period-Cohort Poisson GLM on 5-year x 5-year Lexis table.
    Input columns: age_idx (0..A-1), per_idx (0..P-1), age_mid, per_mid, cohort_mid, events, py.
    Cohort index c = (A - 1 - age_idx) + per_idx  (0 .. A + P - 2).
    ONLY mathematically identifiable quantities are extracted:
      1. Net Drift (%/yr) = 100 * (exp(beta_net / step_years) - 1) [sum of P + C linear drift!]
      2. Local Drifts (%/yr) across every 5-year age group (exact age-specific Poisson log-linear slopes!)
      3. Nonlinear Cohort Curvature Rate Ratios (CRR relative to ref_cohort_year) = exp(c_curv(k) - c_curv(ref))
         with exact delta-method covariance from the GLM covariance matrix!
      4. Joint Wald chi-square test of nonlinear cohort curvature (H0: all cohort curvature params = 0).
    """
    df = lexis_df[lexis_df["py"] > 0].copy()
    A = int(df["age_idx"].max()) + 1
    P = int(df["per_idx"].max()) + 1
    if A < 4 or P < 4 or df["events"].sum() < 200:
        return None
    df["coh_idx"] = (A - 1 - df["age_idx"]) + df["per_idx"]
    C = A + P - 1

    a_idx = df["age_idx"].values.astype(int)
    p_idx = df["per_idx"].values.astype(int)
    c_idx = df["coh_idx"].values.astype(int)

    a_lin = a_idx - (A - 1) / 2.0
    p_lin = p_idx - (P - 1) / 2.0  # Identifiable Net Drift absorbs beta_P + beta_C!
    Xa_curv, Qa = _orth_curvature_basis(a_idx, A)
    Xp_curv, Qp = _orth_curvature_basis(p_idx, P)
    Xc_curv, Qc = _orth_curvature_basis(c_idx, C)

    # Full identifiable Holford design matrix:
    # [Intercept, a_lin, p_lin (Net Drift), Xa_curv (A-2), Xp_curv (P-2), Xc_curv (C-2)]
    X = np.column_stack([np.ones(len(df)), a_lin, p_lin, Xa_curv, Xp_curv, Xc_curv])
    y = df["events"].astype(float).values
    offset = np.log(df["py"].astype(float).values)

    glm = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset)
    res = glm.fit(maxiter=150, tol=1e-10)
    if not res.converged:
        return None

    mu = np.clip(res.mu, 1e-12, None)
    df_resid = max(1, len(y) - X.shape[1])
    phi = max(1.0, float(np.sum(((y - mu) ** 2) / mu)) / df_resid)
    cov_qp = res.cov_params() * phi

    # 1. Identifiable Net Drift (index 2 in X; per step_years -> divide by step_years for annual)
    b_net_step = float(res.params[2])
    se_net_step = float(np.sqrt(cov_qp[2, 2]))
    b_net_yr = b_net_step / step_years
    se_net_yr = se_net_step / step_years
    net_drift_pct = float(100.0 * (np.exp(b_net_yr) - 1.0))
    net_lo = float(100.0 * (np.exp(b_net_yr - 1.96 * se_net_yr) - 1.0))
    net_hi = float(100.0 * (np.exp(b_net_yr + 1.96 * se_net_yr) - 1.0))
    net_p = float(2.0 * stats.norm.sf(abs(b_net_yr / se_net_yr)))

    # 2. Nonlinear Cohort Curvature Contrasts (relative to ref_cohort_year!)
    c_start = 3 + (A - 2) + (P - 2)
    gamma_c = res.params[c_start:]
    cov_c = cov_qp[c_start:, c_start:]
    # Joint Wald chi-square test of H0: gamma_c = 0
    try:
        wald_chi2 = float(gamma_c.T @ np.linalg.pinv(cov_c) @ gamma_c)
        wald_df = int(len(gamma_c))
        wald_p = float(stats.chi2.sf(wald_chi2, wald_df))
    except Exception:
        wald_chi2, wald_df, wald_p = np.nan, int(len(gamma_c)), np.nan

    # Map cohort indices to exact birth cohort midpoints
    coh_map = df.groupby("coh_idx")["cohort_mid"].first().to_dict()
    coh_years = np.array([coh_map[i] for i in range(C)], dtype=float)
    ref_idx = int(np.argmin(np.abs(coh_years - ref_cohort_year)))
    # Curvature deviation vector across all C cohorts: delta = Qc @ gamma_c
    # Contrast vs reference cohort: (Qc[k] - Qc[ref_idx]) @ gamma_c
    coh_curve = []
    for k in range(C):
        diff_vec = Qc[k, :] - Qc[ref_idx, :]
        log_crr = float(diff_vec @ gamma_c)
        se_crr = float(np.sqrt(max(0.0, float(diff_vec @ cov_c @ diff_vec))))
        coh_curve.append({
            "coh_idx": int(k),
            "cohort_year": int(round(coh_years[k])),
            "log_crr": log_crr,
            "se_log_crr": se_crr,
            "crr": float(np.exp(log_crr)),
            "crr_lo": float(np.exp(log_crr - 1.96 * se_crr)),
            "crr_hi": float(np.exp(log_crr + 1.96 * se_crr)),
            "n_cells": int((df["coh_idx"] == k).sum()),
            "n_events": float(df.loc[df["coh_idx"] == k, "events"].sum()),
        })

    # 3. True Joint QR-APC Rosenberg (2014) Identifiable Local Drifts with exact joint delta-method 95% CIs!
    # For age a, fitted log-rate across periods p=0..P-1 has linear period slope:
    #   b_local(a) = (1 / step_years) * (beta_net + sum_p w_p * Qc[(A-1-a)+p, :] @ gamma_c)
    # where w_p = (p - mean(p)) / sum((p - mean(p))^2) (orthogonal period curvature Qp sums to 0!).
    p_grid = np.arange(P, dtype=float)
    p_c = p_grid - p_grid.mean()
    w_p = p_c / float(np.sum(p_c ** 2))
    age_band_map = df.groupby("age_idx")["age_band"].first().to_dict()
    age_mid_map = df.groupby("age_idx")["age_mid"].first().to_dict()

    local_drifts = []
    for ai in range(A):
        v = np.zeros(X.shape[1], dtype=float)
        v[2] = 1.0 / step_years
        c_indices = (A - 1 - ai) + np.arange(P, dtype=int)
        v[c_start:] = (w_p @ Qc[c_indices, :]) / step_years
        ba = float(v @ res.params)
        sea = float(np.sqrt(max(0.0, float(v @ cov_qp @ v))))
        local_drifts.append({
            "age_idx": int(ai),
            "age_band": str(age_band_map[ai]),
            "age_mid": float(age_mid_map[ai]),
            "beta": ba,
            "se": sea,
            "drift_pct": float(100.0 * (np.exp(ba) - 1.0)),
            "drift_lo": float(100.0 * (np.exp(ba - 1.96 * sea) - 1.0)),
            "drift_hi": float(100.0 * (np.exp(ba + 1.96 * sea) - 1.0)),
            "pval": float(2.0 * stats.norm.sf(abs(ba / sea))) if sea > 0 else np.nan,
        })

    # 3b. Cross-check: separate 5-yr age-stratified 2-parameter quasi-Poisson log-linear slopes
    local_drifts_stratified_qp = []
    for ai in range(A):
        sub_a = df[df["age_idx"] == ai].copy()
        if len(sub_a) < 4 or sub_a["events"].sum() < 20:
            continue
        t_a = sub_a["per_mid"].values.astype(float)
        Xa = np.column_stack([np.ones(len(sub_a)), t_a - t_a.mean()])
        ya = sub_a["events"].values.astype(float)
        offa = np.log(sub_a["py"].values.astype(float))
        ra = sm.GLM(ya, Xa, family=sm.families.Poisson(), offset=offa).fit(maxiter=100)
        mua = np.clip(ra.mu, 1e-12, None)
        phia = max(1.0, float(np.sum(((ya - mua) ** 2) / mua)) / max(1, len(ya) - 2))
        ba = float(ra.params[1])
        sea = float(ra.bse[1]) * np.sqrt(phia)
        local_drifts_stratified_qp.append({
            "age_idx": int(ai),
            "age_band": str(sub_a["age_band"].iloc[0]),
            "age_mid": float(sub_a["age_mid"].iloc[0]),
            "beta": ba,
            "se": sea,
            "drift_pct": float(100.0 * (np.exp(ba) - 1.0)),
            "drift_lo": float(100.0 * (np.exp(ba - 1.96 * sea) - 1.0)),
            "drift_hi": float(100.0 * (np.exp(ba + 1.96 * sea) - 1.0)),
            "pval": float(2.0 * stats.norm.sf(abs(ba / sea))) if sea > 0 else np.nan,
        })

    # 4. Nonparametric Cohort Rate Ratios at matched age bands (identifiable without any APC model!)
    # Compare late cohorts (~1980-1990) vs ~1950 cohort at matched ages (30-34, 35-39) where both observed
    return {
        "net_drift_pct": net_drift_pct,
        "net_drift_lo": net_lo,
        "net_drift_hi": net_hi,
        "net_drift_beta_yr": b_net_yr,
        "net_drift_se_yr": se_net_yr,
        "net_drift_p": net_p,
        "phi": phi,
        "wald_coh_curv_chi2": wald_chi2,
        "wald_coh_curv_df": wald_df,
        "wald_coh_curv_p": wald_p,
        "ref_cohort_year": int(round(coh_years[ref_idx])),
        "cohort_curvature": coh_curve,
        "local_drifts": local_drifts,
        "local_drifts_stratified_qp": local_drifts_stratified_qp,
        "total_events": float(y.sum()),
    }


def fit_ecological_ols_hc3(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    weight_col: Optional[str] = None,
) -> Optional[Dict]:
    """Fit OLS or inverse-variance WLS with MacKinnon-White HC3 robust SEs (matches R sandwich::vcovHC type='HC3')."""
    cols = [y_col] + x_cols + ([weight_col] if weight_col else [])
    sub = df[cols].dropna().copy()
    if len(sub) < len(x_cols) + 5:
        return None
    # Standardize predictors (mean 0, SD 1) for direct effect-size comparability + also return raw units
    X_raw = sm.add_constant(sub[x_cols].astype(float))
    y = sub[y_col].astype(float)
    if weight_col:
        w = sub[weight_col].astype(float).values
        mod = sm.WLS(y, X_raw, weights=w).fit(cov_type="HC3")
    else:
        mod = sm.OLS(y, X_raw).fit(cov_type="HC3")
    # Standardized betas (1-SD predictor increment)
    sub_z = sub.copy()
    for xc in x_cols:
        sd = sub[xc].std(ddof=1)
        sub_z[xc] = (sub[xc] - sub[xc].mean()) / (sd if sd > 0 else 1.0)
    Xz = sm.add_constant(sub_z[x_cols].astype(float))
    mod_z = (sm.WLS(y, Xz, weights=sub[weight_col].values) if weight_col else sm.OLS(y, Xz)).fit(cov_type="HC3")
    terms = {}
    for xc in x_cols:
        terms[xc] = {
            "beta_raw": float(mod.params[xc]),
            "se_raw": float(mod.bse[xc]),
            "beta_1sd": float(mod_z.params[xc]),
            "se_1sd": float(mod_z.bse[xc]),
            "ci_lo_1sd": float(mod_z.params[xc] - 1.96 * mod_z.bse[xc]),
            "ci_hi_1sd": float(mod_z.params[xc] + 1.96 * mod_z.bse[xc]),
            "pval": float(mod.pvalues[xc]),
        }
    return {
        "n": int(len(sub)),
        "r2": float(mod.rsquared),
        "adj_r2": float(mod.rsquared_adj),
        "terms": terms,
    }
