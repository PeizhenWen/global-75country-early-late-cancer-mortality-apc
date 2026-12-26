# Early-Onset Versus Late-Onset Cancer Mortality, Incidence, and Overdiagnosis Across 75 Countries: An Age-Period-Cohort Study

Reproducible Python and R 4.5.3 identifiable age-period-cohort (APC) modeling, incidence-mortality divergence index (IMDI) overdiagnosis decomposition, ecological meta-regression, vector figure-generation scripts, and country-level aggregate summary tables accompanying the study above. All analyses rely exclusively on open-access WHO Mortality Database, IARC CI5/GLOBOCAN, World Bank, OECD, and WHO GHO population datasets.

## Contents

### `code/`
- `code/01_download_full_data.py`
- `code/02_analyze_p24.py`
- `code/02b_r_p24_verify.R`
- `code/04_make_figures.py`
- `code/p24_data_loader.py`
- `code/p24_stats_core.py`

### `results/`
- `results/country_panel_table.csv`
- `results/master_results.json`
- `results/multiverse_20specs.csv`
- `results/paired_imdi_summary.csv`
- `results/r_cross_verification.json`
- `results/r_verify_inputs/m1_coding_sensitivities.csv`
- `results/r_verify_inputs/m1_country_site_eapc.csv`
- `results/r_verify_inputs/m1_quasipoisson_sample.csv`
- `results/r_verify_inputs/m2_apc_lexis.csv`
- `results/r_verify_inputs/m3_oecd_validation.csv`
- `results/r_verify_inputs/m3_paired_imdi.csv`
- `results/r_verify_inputs/m4_ecological_panel.csv`
- `results/r_verify_inputs/m5_covid_oe_sample.csv`
- `results/r_verify_inputs/m5_covid_raw_panel.csv`
- `results/site_mortality_summary.csv`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Run the numbered data-acquisition, statistical analysis, independent R cross-verification, and figure-generation scripts in `code/` sequentially. Frozen summary outputs matching the published study are provided in `results/`.

## License

Released under the MIT License (see `LICENSE`).
