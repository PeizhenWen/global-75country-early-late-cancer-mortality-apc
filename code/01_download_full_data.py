#!/usr/bin/env python3
"""
Stage 1 Full Real Public Data Downloader & SHA-256 Sealer for Article 70.
Downloads 100% genuine open-access global cancer surveillance, imaging, and macroeconomic datasets:
  1. WHO Mortality Database (10 official CDN ZIPs: country codes, pop, availability, ICD-9, ICD-10 parts 1-6)
  2. IARC CI5plus Summary (official observed incidence strictly through 2017 ceiling)
  3. IARC GLOBOCAN v3 (2024 release) Live JSON API (populations, cancers, incidence+mortality rates)
  4. WHO GHO OData API (Obesity NCD_BMI_30A, Diabetes NCD_GLUC_04, Alcohol SA_0000001688, Smoking M_Est_smk_curr_std, CT/MRI/Mammo DEVICES08/09/23)
  5. OECD Health Statistics SDMX API (Medical Technology CT/MRI/PET/Mammography density per million)
  6. World Bank v2 API (Country income/region metadata, GDP per capita, Current Health Expenditure per capita, Total Population)

Seals SHA256SUMS.txt inside _WORK/01_raw_data/ and sole manifest _WORK/06_verification/raw_data_sha256.json.
"""
import gzip
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
VER_DIR = BASE_DIR / "_WORK/06_verification"
RAW_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

SESS = requests.Session()
SESS.headers.update({"User-Agent": "AcademicResearch-CancerAPC/1.0"})


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_download(url: str, dest: Path, extra_headers=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 200:
        print(f"  [CACHED] {dest.relative_to(RAW_DIR)} ({dest.stat().st_size/1e6:.2f} MB)")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    cmd = ["curl", "-fsSL", "--retry", "4", "--retry-delay", "3", "-o", str(part)]
    if extra_headers:
        for k, v in extra_headers.items():
            cmd.extend(["-H", f"{k}: {v}"])
    cmd.append(url)
    subprocess.run(cmd, check=True)
    if part.stat().st_size < 100:
        raise RuntimeError(f"Downloaded file unexpectedly small: {dest.name}")
    part.rename(dest)
    print(f"  [OK] {dest.relative_to(RAW_DIR)} ({dest.stat().st_size/1e6:.2f} MB)")
    time.sleep(0.35)


def fetch_json_gz(url: str, dest: Path, timeout: int = 120):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        print(f"  [CACHED] {dest.relative_to(RAW_DIR)} ({dest.stat().st_size/1e6:.2f} MB)")
        return
    r = SESS.get(url, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    part = dest.with_suffix(".gz.part")
    with gzip.open(part, "wt", encoding="utf-8") as gz:
        json.dump(data, gz)
    part.rename(dest)
    print(f"  [OK] {dest.relative_to(RAW_DIR)} ({dest.stat().st_size/1e6:.2f} MB)")
    time.sleep(0.35)


def fetch_wb_indicator(ind: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 500:
        print(f"  [CACHED] {dest.relative_to(RAW_DIR)} ({dest.stat().st_size/1e6:.2f} MB)")
        return
    all_rows = []
    page = 1
    while True:
        url = f"https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&per_page=10000&page={page}"
        r = SESS.get(url, timeout=60)
        r.raise_for_status()
        payload = r.json()
        meta, rows = payload[0], payload[1] or []
        all_rows.extend(rows)
        if page >= int(meta.get("pages", 1)):
            break
        page += 1
        time.sleep(0.35)
    part = dest.with_suffix(".gz.part")
    with gzip.open(part, "wt", encoding="utf-8") as gz:
        json.dump({"indicator": ind, "count": len(all_rows), "data": all_rows}, gz)
    part.rename(dest)
    print(f"  [OK] {dest.relative_to(RAW_DIR)}: {len(all_rows):,} rows ({dest.stat().st_size/1e6:.2f} MB)")
    time.sleep(0.35)


def main():
    print("=" * 78)
    print("ARTICLE 70 (P24) STAGE 1: GLOBAL REGISTRY & EPIDEMIOLOGY LIVE DATA DOWNLOAD")
    print("=" * 78)

    # 1. WHO Mortality Database (10 official CDN ZIPs: ICD-9 + ICD-10 parts 1-6 + pop + codes + availability)
    print("\n[1/6] WHO Mortality Database Official CDN ZIPs (1975-2024)")
    who_base = "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data"
    who_files = [
        "mort_country_codes.zip",
        "mort_availability.zip",
        "mort_pop.zip",
        "morticd09.zip",
        "morticd10_part1.zip",
        "morticd10_part2.zip",
        "morticd10_part3.zip",
        "morticd10_part4.zip",
        "morticd10_part5.zip",
        "morticd10_part6.zip",
    ]
    for fn in who_files:
        curl_download(f"{who_base}/{fn}", RAW_DIR / "who_mortality" / fn)

    # 2. IARC CI5plus Summary (strictly through 2017 ceiling!)
    print("\n[2/6] IARC CI5plus Summary (Observed Registry Incidence Through 2017 Ceiling)")
    curl_download(
        "https://gco.iarc.who.int/media/ci5/data/ci5plus/CI5plus_Summary.zip",
        RAW_DIR / "iarc_ci5plus/CI5plus_Summary.zip",
    )

    # 3. IARC GLOBOCAN v3 (2024) Live JSON API
    print("\n[3/6] IARC GLOBOCAN v3 (2024) Live JSON API")
    gbase = "https://canapi.iarc.who.int/api/globocan/v3/2024"
    fetch_json_gz(f"{gbase}/meta/populations/all/", RAW_DIR / "iarc_globocan/globocan_populations.json.gz")
    fetch_json_gz(f"{gbase}/meta/cancers/all/", RAW_DIR / "iarc_globocan/globocan_cancers.json.gz")
    fetch_json_gz(f"{gbase}/data/rate/0_1/0_1_2/all/all/", RAW_DIR / "iarc_globocan/globocan_rates_all_ages.json.gz", timeout=180)
    # Age-stratified GLOBOCAN (Early 20-49: ages_group=4_9; Late 50-84+: ages_group=10_17)
    fetch_json_gz(f"{gbase}/data/rate/0_1/0/all/all/?ages_group=4_9", RAW_DIR / "iarc_globocan/globocan_rates_early_20_49.json.gz", timeout=180)
    fetch_json_gz(f"{gbase}/data/rate/0_1/0/all/all/?ages_group=10_17", RAW_DIR / "iarc_globocan/globocan_rates_late_50_plus.json.gz", timeout=180)

    # 4. WHO GHO OData API (Metabolic / Behavioral Risk Factors & Diagnostic Imaging)
    print("\n[4/6] WHO Global Health Observatory (GHO) OData Indicators")
    gho_inds = [
        "NCD_BMI_30A",         # Adult obesity prevalence (BMI >= 30)
        "NCD_GLUC_04",         # Raised fasting blood glucose / diabetes
        "SA_0000001688",       # Alcohol per capita consumption (15+ years)
        "M_Est_smk_curr_std",  # Age-standardized current tobacco smoking
        "DEVICES08",           # MRI units per million
        "DEVICES09",           # CT scanners per million
        "DEVICES23",           # Mammography units per million
    ]
    for ind in gho_inds:
        fetch_json_gz(f"https://ghoapi.azureedge.net/api/{ind}", RAW_DIR / "who_gho" / f"gho_{ind}.json.gz")

    # 5. OECD Health Statistics SDMX (CT/MRI/PET/Mammograph per million)
    print("\n[5/6] OECD Health Statistics SDMX Diagnostic Imaging Technology")
    oecd_dest = RAW_DIR / "oecd_health/oecd_med_tech.csv.gz"
    if not oecd_dest.exists() or oecd_dest.stat().st_size < 1000:
        r = SESS.get(
            "https://sdmx.oecd.org/public/rest/data/OECD.ELS.HD,DSD_HEALTH_REAC_HOSP@DF_MED_TECH,/all",
            headers={"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"},
            timeout=120,
        )
        r.raise_for_status()
        oecd_dest.parent.mkdir(parents=True, exist_ok=True)
        part = oecd_dest.with_suffix(".gz.part")
        with gzip.open(part, "wt", encoding="utf-8") as gz:
            gz.write(r.text)
        part.rename(oecd_dest)
        print(f"  [OK] oecd_health/oecd_med_tech.csv.gz ({len(r.text.splitlines())-1:,} rows, {oecd_dest.stat().st_size/1e6:.2f} MB)")
        time.sleep(0.35)
    else:
        print(f"  [CACHED] oecd_health/oecd_med_tech.csv.gz")

    # 6. World Bank Indicators API v2 (Income groups + GDP per capita + Health Expenditure + Pop + 5-yr Age-Sex Pop)
    print("\n[6/6] World Bank API v2 Country Metadata, Macroeconomic & 5-Year Age-Sex Population Indicators")
    fetch_json_gz("https://api.worldbank.org/v2/country?format=json&per_page=500", RAW_DIR / "worldbank/wb_countries.json.gz")
    for ind in ("NY.GDP.PCAP.CD", "SH.XPD.CHEX.PC.CD", "SP.POP.TOTL"):
        fetch_wb_indicator(ind, RAW_DIR / "worldbank" / f"wb_{ind}.json.gz")

    # Official UN WPP / World Bank 5-year age-sex population (1975-2024) to supplement WHO mort_pop gaps (e.g., USA 2008-2023)
    wb_5yr_dest = RAW_DIR / "worldbank/wb_pop_5yr_agesex_1975_2024.json.gz"
    if not wb_5yr_dest.exists() or wb_5yr_dest.stat().st_size < 10000:
        bands = ["1519", "2024", "2529", "3034", "3539", "4044", "4549", "5054", "5559", "6064", "6569", "7074", "7579", "80UP"]
        inds = ["SP.POP.TOTL.MA.IN", "SP.POP.TOTL.FE.IN"]
        for sx in ("MA", "FE"):
            for b in bands:
                inds.append(f"SP.POP.{b}.{sx}.5Y")
        out_5yr = {}
        for ind in inds:
            rows_i = []
            page = 1
            while True:
                u = f"https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&date=1975:2024&per_page=10000&page={page}"
                for attempt in range(4):
                    try:
                        r = SESS.get(u, timeout=90)
                        r.raise_for_status()
                        break
                    except Exception as exc:
                        if attempt == 3:
                            raise
                        print(f"    [RETRY {attempt+1}] {ind} p{page}: {exc}")
                        time.sleep(3 * (attempt + 1))
                pl = r.json()
                meta, rows = pl[0], pl[1] or []
                for rw in rows:
                    if rw.get("value") is not None and rw.get("countryiso3code"):
                        rows_i.append((rw["countryiso3code"], int(rw["date"]), float(rw["value"])))
                if page >= int(meta.get("pages", 1)):
                    break
                page += 1
                time.sleep(0.35)
            out_5yr[ind] = rows_i
            print(f"    [WB-5Y] {ind}: {len(rows_i):,} rows")
            time.sleep(0.35)
        part = wb_5yr_dest.with_suffix(".gz.part")
        with gzip.open(part, "wt", encoding="utf-8") as gz:
            json.dump(out_5yr, gz)
        part.rename(wb_5yr_dest)
        print(f"  [OK] worldbank/wb_pop_5yr_agesex_1975_2024.json.gz ({len(out_5yr)} indicators, {wb_5yr_dest.stat().st_size/1e6:.2f} MB)")
    else:
        print(f"  [CACHED] worldbank/wb_pop_5yr_agesex_1975_2024.json.gz")

    # Lock Cryptographic SHA-256 Manifests (sole JSON in 06_verification + SHA256SUMS.txt in 01_raw_data)
    print("\n=== LOCKING CRYPTOGRAPHIC SHA-256 MANIFEST ===")
    files = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS.txt", ".DS_Store") and not p.name.endswith(".part")
    )
    shasum_lines = []
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_files": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
        "files": {},
    }
    for p in files:
        rel = str(p.relative_to(RAW_DIR))
        h = sha256_file(p)
        shasum_lines.append(f"{h}  {rel}")
        manifest["files"][rel] = {"sha256": h, "bytes": p.stat().st_size}

    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(shasum_lines) + "\n", encoding="utf-8")
    (VER_DIR / "raw_data_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"=== DOWNLOAD & SHA-256 LOCK COMPLETE: {len(files)} files, {manifest['total_bytes']/1e6:.2f} MB ===")


if __name__ == "__main__":
    main()
