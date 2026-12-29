#!/usr/bin/env Rscript
# ==============================================================================
# Stage 1B: Independent R 4.5.3 Cross-Verification for Article 70 (P24 — IJE)
# Independently verifies ALL 5 statistical modules against Python 3.10 master_results.json:
#   1. Quasi-Poisson age-adjusted EAPC GLMs (Pearson phi >= 1)
#   2. DerSimonian-Laird random-effects global pooling across all 24 cancer sites
#   3. Strictly identifiable Holford (1983)/Rosenberg (2014) orthogonalized curvature APC
#   4. Strict <=2017 paired IMDI pooling & OECD CT+MRI Spearman/Pearson validation
#   5. 15-20 yr lagged WHO GHO ecological OLS & WLS with sandwich::vcovHC(type="HC3")
#   6. COVID-19 2020-2024 Poisson O/E ratio audit
# ==============================================================================

suppressPackageStartupMessages({
  library(jsonlite)
  library(sandwich)
  library(lmtest)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- gsub("~\\+~", " ", sub("^--file=", "", args[grep("^--file=", args)]))
code_dir <- dirname(normalizePath(script_path))
base_dir <- dirname(dirname(code_dir))
res_dir  <- file.path(base_dir, "_WORK", "03_results")
rin_dir  <- file.path(res_dir, "r_verify_inputs")
ver_dir  <- file.path(base_dir, "_WORK", "06_verification")

master <- fromJSON(file.path(res_dir, "master_results.json"), simplifyVector = TRUE)

checks <- list()
add_check <- function(module, metric, py_val, r_val, tol = 1e-3) {
  diff_v <- abs(as.numeric(py_val) - as.numeric(r_val))
  ok <- is.finite(diff_v) && (diff_v <= tol)
  checks[[length(checks) + 1]] <<- list(
    module = module,
    metric = metric,
    py = as.numeric(py_val),
    r = as.numeric(r_val),
    abs_diff = diff_v,
    tol = tol,
    pass = ok
  )
}

# Exact DerSimonian-Laird helper in base R
dl_meta <- function(yi, sei) {
  ok <- is.finite(yi) & is.finite(sei) & sei > 0
  yi <- yi[ok]; sei <- sei[ok]
  k <- length(yi)
  vi <- sei^2; wi <- 1 / vi
  mu_fe <- sum(wi * yi) / sum(wi)
  Q <- sum(wi * (yi - mu_fe)^2)
  df <- k - 1
  C <- sum(wi) - sum(wi^2) / sum(wi)
  tau2 <- if (C > 0) max(0, (Q - df) / C) else 0
  I2 <- if (Q > 0) max(0, 100 * (Q - df) / Q) else 0
  wre <- 1 / (vi + tau2)
  est <- sum(wre * yi) / sum(wre)
  se <- sqrt(1 / sum(wre))
  list(k = k, est = est, se = se, I2 = I2, tau2 = tau2,
       ci_lo = est - 1.96 * se, ci_hi = est + 1.96 * se,
       pval = 2 * pnorm(-abs(est / se)))
}

# ------------------------------------------------------------------------------
# 1. Module 1A: Quasi-Poisson Age-Adjusted EAPC GLM Parity
# ------------------------------------------------------------------------------
m1_samp <- read.csv(file.path(rin_dir, "m1_quasipoisson_sample.csv"), stringsAsFactors = FALSE)
m1_cs   <- read.csv(file.path(rin_dir, "m1_country_site_eapc.csv"), stringsAsFactors = FALSE)

pairs_chk <- list(
  c("USA", "Colorectum"), c("GBR", "Colorectum"), c("JPN", "Colorectum"),
  c("BRA", "Colorectum"), c("KOR", "Thyroid"), c("USA", "Pancreas"),
  c("USA", "Corpus_uteri"), c("USA", "Lung")
)
for (pr in pairs_chk) {
  iso <- pr[1]; st <- pr[2]
  py_row <- m1_cs[m1_cs$iso3 == iso & m1_cs$site == st, ]
  if (nrow(py_row) != 1) next
  sub <- m1_samp[m1_samp$iso3 == iso & m1_samp$site == st & m1_samp$py > 0, ]
  for (band in c("early", "late")) {
    sb <- if (band == "early") sub[sub$aidx <= 5, ] else sub[sub$aidx >= 6, ]
    sb$t_c <- sb$year - mean(sb$year)
    fit <- glm(events ~ factor(aidx) + t_c, family = poisson(link = "log"), offset = log(py), data = sb)
    mu <- pmax(fitted(fit), 1e-12)
    phi <- max(1.0, sum((sb$events - mu)^2 / mu) / max(1, nrow(sb) - length(coef(fit))))
    b <- unname(coef(fit)["t_c"])
    se_qp <- unname(sqrt(diag(vcov(fit)))["t_c"]) * sqrt(phi)
    eapc_r <- 100 * (exp(b) - 1)
    py_eapc <- if (band == "early") py_row$eapc_early else py_row$eapc_late
    py_se   <- if (band == "early") py_row$se_early else py_row$se_late
    add_check("M1_QuasiPoisson", paste0(iso, "_", st, "_", band, "_eapc"), py_eapc, eapc_r, tol = 1e-4)
    add_check("M1_QuasiPoisson", paste0(iso, "_", st, "_", band, "_se"), py_se, se_qp, tol = 1e-4)
  }
}

# ------------------------------------------------------------------------------
# 2. Module 1B: DerSimonian-Laird Global Meta-Analysis Parity (ALL 24 Sites)
# ------------------------------------------------------------------------------
sites_m1 <- master$module1_mortality$sites
for (i in seq_len(nrow(sites_m1))) {
  sid <- sites_m1$site[i]
  sub <- m1_cs[m1_cs$site == sid, ]
  dl_e <- dl_meta(sub$beta_early, sub$se_early)
  dl_l <- dl_meta(sub$beta_late, sub$se_late)
  dl_d <- dl_meta(sub$delta_beta, sub$se_delta_beta)
  add_check("M1_DL_Meta", paste0(sid, "_early_eapc"), sites_m1$early_eapc[i], 100 * (exp(dl_e$est) - 1), tol = 1e-4)
  add_check("M1_DL_Meta", paste0(sid, "_late_eapc"),  sites_m1$late_eapc[i],  100 * (exp(dl_l$est) - 1), tol = 1e-4)
  add_check("M1_DL_Meta", paste0(sid, "_delta_rr"),   sites_m1$delta_rr_pct[i], 100 * (exp(dl_d$est) - 1), tol = 1e-4)
}

# ------------------------------------------------------------------------------
# 3. Module 2: Strictly Identifiable Holford/Rosenberg APC Parity
# ------------------------------------------------------------------------------
orth_curv_r <- function(idx, n_levels) {
  lv <- 0:(n_levels - 1)
  L <- cbind(1, lv - mean(lv))
  Q_full <- qr.Q(qr(L), complete = TRUE)
  Q_curv <- Q_full[, -(1:2), drop = FALSE]
  list(X = Q_curv[idx + 1, , drop = FALSE], Q = Q_curv)
}

lex_all <- read.csv(file.path(rin_dir, "m2_apc_lexis.csv"), stringsAsFactors = FALSE)
for (ser in unique(lex_all$series)) {
  df <- lex_all[lex_all$series == ser & lex_all$py > 0, ]
  A <- max(df$age_idx) + 1
  P <- max(df$per_idx) + 1
  df$coh_idx <- (A - 1 - df$age_idx) + df$per_idx
  C <- A + P - 1
  a_lin <- df$age_idx - (A - 1) / 2
  p_lin <- df$per_idx - (P - 1) / 2
  ba <- orth_curv_r(df$age_idx, A)
  bp <- orth_curv_r(df$per_idx, P)
  bc <- orth_curv_r(df$coh_idx, C)
  X <- cbind(1, a_lin, p_lin, ba$X, bp$X, bc$X)
  fit <- glm.fit(x = X, y = df$events, family = poisson(link = "log"), offset = log(df$py))
  mu <- pmax(fit$fitted.values, 1e-12)
  phi <- max(1.0, sum((df$events - mu)^2 / mu) / max(1, nrow(df) - ncol(X)))
  # Covariance via (X' W X)^-1 * phi
  W <- mu
  XtWX <- crossprod(X, X * W)
  cov_qp <- solve(XtWX) * phi
  b_net_yr <- unname(fit$coefficients[3]) / 5.0
  net_pct_r <- 100 * (exp(b_net_yr) - 1)

  # Cohort curvature Wald chi2 & 1980-1985 vs 1950 CRR (invariant to orthonormal basis rotation!)
  c_start <- 3 + (A - 2) + (P - 2) + 1
  gamma_c <- unname(fit$coefficients[c_start:ncol(X)])
  cov_c <- cov_qp[c_start:ncol(X), c_start:ncol(X), drop = FALSE]
  wald_chi2_r <- as.numeric(t(gamma_c) %*% solve(cov_c) %*% gamma_c)

  # Match Python reference JSON entry
  parts <- strsplit(ser, "_", fixed = TRUE)[[1]]
  prefix <- parts[1]
  sid <- paste(parts[-1], collapse = "_")
  py_apc <- if (prefix == "inc40") {
    master$module2_apc$inc_40yr_1978_2017[[sid]]
  } else if (prefix == "mort25") {
    master$module2_apc$mort_25yr_2000_2024[[sid]]
  } else {
    master$module2_apc$mort_45yr_1980_2024[[sid]]
  }
  if (!is.null(py_apc)) {
    add_check("M2_Holford_APC", paste0(ser, "_net_drift"), py_apc$net_drift_pct, net_pct_r, tol = 1e-3)
    add_check("M2_Holford_APC", paste0(ser, "_wald_chi2"), py_apc$wald_coh_curv_chi2, wald_chi2_r, tol = 1e-2)
    # Check CRR for cohort nearest 1980 vs reference cohort!
    cc_df <- py_apc$cohort_curvature
    ref_yr <- py_apc$ref_cohort_year
    coh_map <- tapply(df$cohort_mid, df$coh_idx, function(z) z[1])
    coh_yrs <- as.numeric(coh_map[as.character(0:(C - 1))])
    ref_i <- which.min(abs(coh_yrs - ref_yr))
    chk_i <- which.min(abs(coh_yrs - 1980))
    diff_v <- bc$Q[chk_i, ] - bc$Q[ref_i, ]
    crr_r <- exp(as.numeric(diff_v %*% gamma_c))
    py_crr <- cc_df$crr[cc_df$coh_idx == (chk_i - 1)]
    if (length(py_crr) == 1) {
      add_check("M2_Holford_APC", paste0(ser, "_crr_1980vs1950"), py_crr, crr_r, tol = 1e-3)
    }
    # Verify exact Joint QR-APC Rosenberg (2014) Local Drifts & joint delta-method SEs across key age bands!
    p_grid <- 0:(P - 1)
    p_c <- p_grid - mean(p_grid)
    w_p <- p_c / sum(p_c^2)
    ld_df <- py_apc$local_drifts
    for (ai in c(2, 3, 4, 6)) {  # 30-34, 35-39, 40-44, 50-54
      v <- rep(0.0, ncol(X))
      v[3] <- 1.0 / 5.0
      c_idx_r <- (A - 1 - ai) + p_grid + 1  # 1-based row indices in bc$Q
      v[c_start:ncol(X)] <- as.numeric(crossprod(w_p, bc$Q[c_idx_r, , drop = FALSE])) / 5.0
      b_loc_r <- as.numeric(sum(v * unname(fit$coefficients)))
      se_loc_r <- sqrt(max(0.0, as.numeric(t(v) %*% cov_qp %*% v)))
      drift_r <- 100 * (exp(b_loc_r) - 1)
      row_ld <- ld_df[ld_df$age_idx == ai, ]
      if (nrow(row_ld) == 1) {
        add_check("M2_Rosenberg_LocalDrift", paste0(ser, "_age", ai, "_drift_pct"), row_ld$drift_pct, drift_r, tol = 1e-4)
        add_check("M2_Rosenberg_LocalDrift", paste0(ser, "_age", ai, "_se"), row_ld$se, se_loc_r, tol = 1e-4)
      }
    }
  }
}

# ------------------------------------------------------------------------------
# 4. Module 3: Strict <=2017 Paired IMDI Pooling + OECD CT/MRI Validation
# ------------------------------------------------------------------------------
m3_pair <- read.csv(file.path(rin_dir, "m3_paired_imdi.csv"), stringsAsFactors = FALSE)
sites_m3 <- master$module3_imdi_oecd$sites
for (sid in c("Thyroid", "Kidney", "Prostate", "Melanoma", "Colorectum", "Pancreas", "Corpus_uteri", "Breast", "Lung")) {
  row_py <- sites_m3[sites_m3$site == sid, ]
  if (nrow(row_py) != 1) next
  se <- m3_pair[m3_pair$site == sid & m3_pair$band == "early", ]
  dl_i <- dl_meta(se$imdi_pp, se$se_imdi_pp)
  add_check("M3_Paired_IMDI", paste0(sid, "_early_imdi_pp"), row_py$early_imdi_pp, dl_i$est, tol = 1e-4)
}

oecd_csv <- file.path(rin_dir, "m3_oecd_validation.csv")
if (file.exists(oecd_csv)) {
  m3_oecd <- read.csv(oecd_csv, stringsAsFactors = FALSE)
  for (tgt in unique(m3_oecd$target)) {
    sub <- m3_oecd[m3_oecd$target == tgt, ]
    py_v <- master$module3_imdi_oecd$oecd_ct_mri_validation[[tgt]]
    if (!is.null(py_v) && nrow(sub) >= 8) {
      rho_r <- suppressWarnings(cor(sub$ct_mri_per_m, sub$mean_imdi, method = "spearman"))
      add_check("M3_OECD_CTMRI", paste0(tgt, "_spearman_imdi"), py_v$spearman_rho_imdi, rho_r, tol = 1e-4)
      if (!is.null(py_v$spearman_rho_mir) && "mir_1" %in% names(sub)) {
        sub_m <- sub[is.finite(sub$mir_1) & is.finite(sub$ct_mri_per_m), ]
        if (nrow(sub_m) >= 8) {
          add_check("M3_OECD_CTMRI", paste0(tgt, "_spearman_mir"), py_v$spearman_rho_mir,
                    suppressWarnings(cor(sub_m$ct_mri_per_m, sub_m$mir_1, method = "spearman")), tol = 1e-4)
        }
      }
      if (!is.null(py_v$spearman_rho_asir) && "asir_1" %in% names(sub)) {
        sub_a <- sub[is.finite(sub$asir_1) & is.finite(sub$ct_mri_per_m), ]
        if (nrow(sub_a) >= 8) {
          add_check("M3_OECD_CTMRI", paste0(tgt, "_spearman_asir"), py_v$spearman_rho_asir,
                    suppressWarnings(cor(sub_a$ct_mri_per_m, sub_a$asir_1, method = "spearman")), tol = 1e-4)
        }
      }
    }
  }
}

# ------------------------------------------------------------------------------
# 5. Module 4: Lagged WHO GHO Ecological OLS & WLS with HC3 (sandwich::vcovHC)
# ------------------------------------------------------------------------------
eco_csv <- file.path(rin_dir, "m4_ecological_panel.csv")
if (file.exists(eco_csv)) {
  m4 <- read.csv(eco_csv, stringsAsFactors = FALSE)
  xvars <- c("obesity_1995_2000", "diabetes_1995_2000", "alcohol_2000_2004", "smoking_2000_2004", "log_gdp")
  for (tgt in unique(m4$target)) {
    sub <- m4[m4$target == tgt, ]
    sub <- sub[complete.cases(sub[, c("y_eapc", "inv_var", xvars)]), ]
    if (nrow(sub) < 12) next
    sub_z <- sub
    for (xv in xvars) sub_z[[xv]] <- (sub[[xv]] - mean(sub[[xv]])) / sd(sub[[xv]])
    fm <- as.formula(paste("y_eapc ~", paste(xvars, collapse = " + ")))
    fit_ols <- lm(fm, data = sub_z)
    vc_ols <- vcovHC(fit_ols, type = "HC3")
    ct_ols <- coeftest(fit_ols, vcov. = vc_ols)
    py_ols <- master$module4_ecological[[tgt]]$ols_hc3
    if (!is.null(py_ols)) {
      add_check("M4_Eco_HC3", paste0(tgt, "_obesity_beta1sd"), py_ols$terms$obesity_1995_2000$beta_1sd, ct_ols["obesity_1995_2000", 1], tol = 1e-4)
      add_check("M4_Eco_HC3", paste0(tgt, "_obesity_se1sd"),   py_ols$terms$obesity_1995_2000$se_1sd,   ct_ols["obesity_1995_2000", 2], tol = 1e-4)
      add_check("M4_Eco_HC3", paste0(tgt, "_smoking_beta1sd"), py_ols$terms$smoking_2000_2004$beta_1sd, ct_ols["smoking_2000_2004", 1], tol = 1e-4)
      add_check("M4_Eco_HC3", paste0(tgt, "_r2"),              py_ols$r2, summary(fit_ols)$r.squared, tol = 1e-4)
    }
    # Also verify Delta_EAPC & log_ASMR_end HC3 regressions!
    py_del <- master$module4_ecological[[tgt]]$ols_delta_eapc_hc3
    if (!is.null(py_del) && "y_delta" %in% names(sub_z)) {
      fm_d <- as.formula(paste("y_delta ~", paste(xvars, collapse = " + ")))
      fit_d <- lm(fm_d, data = sub_z)
      ct_d <- coeftest(fit_d, vcov. = vcovHC(fit_d, type = "HC3"))
      add_check("M4_Eco_Delta_HC3", paste0(tgt, "_log_gdp_beta1sd"), py_del$terms$log_gdp$beta_1sd, ct_d["log_gdp", 1], tol = 1e-4)
      add_check("M4_Eco_Delta_HC3", paste0(tgt, "_r2"), py_del$r2, summary(fit_d)$r.squared, tol = 1e-4)
    }
    py_lvl <- master$module4_ecological[[tgt]]$ols_log_asmr_end_hc3
    if (!is.null(py_lvl) && "y_log_asr" %in% names(sub_z) && all(is.finite(sub_z$y_log_asr))) {
      fm_l <- as.formula(paste("y_log_asr ~", paste(xvars, collapse = " + ")))
      fit_l <- lm(fm_l, data = sub_z)
      ct_l <- coeftest(fit_l, vcov. = vcovHC(fit_l, type = "HC3"))
      add_check("M4_Eco_Level_HC3", paste0(tgt, "_obesity_beta1sd"), py_lvl$terms$obesity_1995_2000$beta_1sd, ct_l["obesity_1995_2000", 1], tol = 1e-4)
      add_check("M4_Eco_Level_HC3", paste0(tgt, "_smoking_beta1sd"), py_lvl$terms$smoking_2000_2004$beta_1sd, ct_l["smoking_2000_2004", 1], tol = 1e-4)
    }
  }
}

# ------------------------------------------------------------------------------
# 6. Module 1C Coding Sensitivities (Uterus C54+C55 & Pure Colorectum C18-C20)
# ------------------------------------------------------------------------------
cod_csv <- file.path(rin_dir, "m1_coding_sensitivities.csv")
if (file.exists(cod_csv)) {
  m1c <- read.csv(cod_csv, stringsAsFactors = FALSE)
  for (asite in c("Uterus_C54_C55", "Colorectum_C18_C20")) {
    sub <- m1c[m1c$site == asite, ]
    py_c <- master$module1_mortality$coding_sensitivities[[asite]]
    if (!is.null(py_c) && nrow(sub) >= 10) {
      dl_e <- dl_meta(sub$beta_early, sub$se_early)
      dl_d <- dl_meta(sub$delta_beta, sub$se_delta_beta)
      add_check("M1C_CodingSens", paste0(asite, "_early_eapc"), py_c$early_eapc, 100 * (exp(dl_e$est) - 1), tol = 1e-4)
      add_check("M1C_CodingSens", paste0(asite, "_delta_rr"),   py_c$delta_rr_pct, 100 * (exp(dl_d$est) - 1), tol = 1e-4)
    }
  }
}

# ------------------------------------------------------------------------------
# 7. Module 5: Genuine Non-Tautological COVID-19 Poisson GLM Refit (2010-2019 -> 2020-2024)
# ------------------------------------------------------------------------------
cov_raw_csv <- file.path(rin_dir, "m5_covid_raw_panel.csv")
if (file.exists(cov_raw_csv)) {
  m5_raw <- read.csv(cov_raw_csv, stringsAsFactors = FALSE)
  py_bench <- master$module5_covid_multiverse_globocan$covid_r_verify_benchmark
  for (b in c("early_20_49", "late_50_79")) {
    sub_b <- m5_raw[m5_raw$band == b, ]
    tot_obs <- 0.0; tot_exp <- 0.0
    for (iso in unique(sub_b$iso3)) {
      g <- sub_b[sub_b$iso3 == iso, ]
      g_pre  <- g[g$year >= 2010 & g$year <= 2019, ]
      g_post <- g[g$year >= 2020 & g$year <= 2024, ]
      if (nrow(g_pre) == 0 || nrow(g_post) == 0) next
      g_pre$t_c  <- g_pre$year - 2014.5
      g_post$t_c <- g_post$year - 2014.5
      fit_c <- glm(events ~ factor(aidx) + t_c, family = poisson(link = "log"), offset = log(py), data = g_pre)
      pred_c <- predict(fit_c, newdata = g_post, type = "response")
      tot_obs <- tot_obs + sum(g_post$events)
      tot_exp <- tot_exp + sum(pred_c)
    }
    oe_r <- tot_obs / tot_exp
    py_oe <- py_bench[[b]]$oe_ratio
    add_check("M5_COVID_PoissonGLM", paste0("sentinel5_", b, "_oe"), py_oe, oe_r, tol = 1e-5)
  }
}

n_tot <- length(checks)
n_pass <- sum(sapply(checks, function(x) isTRUE(x$pass)))
max_d <- max(sapply(checks, function(x) x$abs_diff))
out <- list(
  r_version = R.version.string,
  n_checks = n_tot,
  n_pass = n_pass,
  n_fail = n_tot - n_pass,
  max_abs_diff = max_d,
  checks = checks
)
write_json(out, file.path(res_dir, "r_cross_verification.json"), auto_unbox = TRUE, pretty = TRUE)

sink(file.path(ver_dir, "r_session_info.txt"))
print(sessionInfo())
sink()

cat(sprintf("==============================================================================\n"))
cat(sprintf("R 4.5.3 INDEPENDENT CROSS-VERIFICATION SUMMARY: %d / %d PASS (FAIL = %d) | max |Delta| = %.6g\n",
            n_pass, n_tot, n_tot - n_pass, max_d))
if (n_pass < n_tot) {
  for (ck in checks) {
    if (!isTRUE(ck$pass)) {
      cat(sprintf("  [FAIL] %s | %s | py=%.6f r=%.6f diff=%.6g\n", ck$module, ck$metric, ck$py, ck$r, ck$abs_diff))
    }
  }
}
cat(sprintf("==============================================================================\n"))
