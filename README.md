# Early-Onset Versus Late-Onset Cancer Mortality and Incidence Trends Across 75 Countries and Territories: An Age-Period-Cohort Study

Reproducible Python 3.10 and R 4.5.3 statistical pipeline, identifiable Holford–Rosenberg QR-APC modeling (including exact joint QR-APC Rosenberg 5-year Local Drifts and country-fixed-effects/leave-one-panel-out audits), calendar-matched Incidence–Mortality Divergence Index (IMDI) and descriptive Incidence Share decomposition, secondary negative-control ecological audits, vector figure-generation scripts, and aggregate summary tables accompanying the study above. All analyses rely exclusively on open-access WHO Mortality Database, IARC CI5plus, IARC GLOBOCAN 2024, World Bank, OECD Health Statistics, and WHO Global Health Observatory datasets.

## Highlights (Reproducibility Release)

- **405 / 405 independent Python 3.10 vs R 4.5.3 dual-engine numerical verification checks passed** (`results/r_cross_verification.json`; max `|Δ| = 9.67 × 10⁻⁷`), explicitly verifying joint QR-APC Rosenberg (2014) Local Drifts and joint delta-method SEs across 40-year CI5plus incidence (`n = 11` constant panels, all 24 malignancies), 25-year WHO ICD-10 mortality (`n = 62`), and 45-year bridged mortality (`n = 48`).
- **Complete sensitivity & audit suite** (`code/06_sensitivity_audits.py` → `results/sensitivity_audits.json`): joint QR-APC Rosenberg vs age-stratified quasi-Poisson drift cross-check, country-fixed-effects (`α_country`), leave-USA-out, and 11-panel leave-one-panel-out APC audits (`1.60–1.72`; excl. UK `1.6048` [`1.4067–1.8309`]), GLOBOCAN 2024 global death coverage shares across 74 matched populations (Hong Kong SAR aggregated within China; 26.3% at ages 20–49; 44.4% at ≥50), full multiverse DL heterogeneity (`τ²`, `I²`, 95% prediction intervals for S01–S20) and death-/population-weighted pooling sensitivities (S21–S29), death-weighted C54 uterine coding-completeness regression (`R² = 0.335, P = 0.0007`), formal piecewise/joinpoint post-2008 colorectal breakpoint tests (`P = 2.0 × 10⁻¹³`), independent 4-decimal verification of Esophagus (`C15`) vs Lip/oral cavity/pharynx (`C00–C14`), and protocol-vs-revised quadrant-switching audits.

## Contents

### `code/`
- `code/01_download_full_data.py` — Open-access archive acquisition
- `code/02_analyze_p24.py` — Primary 5-module statistical analysis, all-24-site 40-year APC, 25-year & 45-year mortality APC, IMDI/Incidence Share decomposition, and 20-specification multiverse
- `code/02b_r_p24_verify.R` — Independent R 4.5.3 cross-verification (405 numerical checks including joint QR-APC Rosenberg Local Drifts & SEs)
- `code/04_make_figures.py` — Pure vector PDF + 300-DPI PNG figure generator (`Figure 1`–`Figure 3`, `Figure S1`–`Figure S4`)
- `code/06_sensitivity_audits.py` — Country-fixed-effects APC, leave-one-panel-out, GLOBOCAN 2024 coverage, weighted global sensitivity, C54 coding regression, and 2008 colorectal breakpoint audits
- `code/p24_data_loader.py` — Data harmonization and crosswalk utilities
- `code/p24_stats_core.py` — Quasi-Poisson EAPC, DerSimonian–Laird random-effects (+ `τ²`, `I²`, 95% prediction intervals), and identifiable Holford–Rosenberg QR-APC core

### `results/`
- `results/sensitivity_audits.json`
- `results/country_panel_table.csv`
- `results/master_results.json`
- `results/multiverse_20specs.csv`
- `results/paired_imdi_summary.csv`
- `results/r_cross_verification.json`
- `results/site_mortality_summary.csv`
- `results/r_verify_inputs/*.csv` (9 deterministic R-verification input tables)

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Run the numbered scripts in `code/` sequentially (`01_download_full_data.py` → `02_analyze_p24.py` → `02b_r_p24_verify.R` → `06_sensitivity_audits.py` → `04_make_figures.py`). Frozen summary outputs matching the manuscript are provided in `results/`.

## License

Released under the MIT License (see `LICENSE`).
