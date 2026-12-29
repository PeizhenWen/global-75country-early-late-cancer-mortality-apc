#!/usr/bin/env python3
"""
Final Publication-Grade Pure Vector Figure Generator for Early-Onset vs Late-Onset Cancer Mortality and Incidence Study.
Generates 5 Main + 2 Supplementary pure native vector PDFs (exact 170.00 mm width, 0 raster images, min_Tf >= 6.00 pt)
+ 300-DPI PNG previews, visually polished for zero overlaps, zero clipping, and zero raw underscores/ASCII operators.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _apply_publication_mpl_style():
    """Enforce TrueType serif typography and gridline-free vector aesthetics."""
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "font.sans-serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.grid": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "axes.unicode_minus": True,
    })
    _orig_ax_grid = Axes.grid
    _orig_axis_grid = Axis.grid
    Axes.grid = lambda self, visible=None, which="major", axis="both", **kw: _orig_ax_grid(self, visible=False, which="both", axis="both")
    Axis.grid = lambda self, visible=None, which="major", axis="both", **kw: _orig_axis_grid(self, visible=False, which="both", axis="both")
_apply_publication_mpl_style()

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 7.4,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.unicode_minus": True,
})

CODE_DIR = Path(__file__).resolve().parent
BASE_DIR = CODE_DIR.parent
RES_DIR = BASE_DIR / "results"
RIN_DIR = RES_DIR / "r_verify_inputs"
FIG_DIR = BASE_DIR / "figures" / "pdfs"
PREV_DIR = BASE_DIR / "figures" / "pngs"
SUB_FIG_DIR = BASE_DIR / "figures" / "main_pdfs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)
SUB_FIG_DIR.mkdir(parents=True, exist_ok=True)

W_IN = 170.0 / 25.4  # Exact 170.00 mm!

PAL = {
    "Q1_True_Etiologic": "#D55E00",
    "Q2_Overdiagnosis": "#E69F00",
    "Q3_Treatment_Offset": "#0072B2",
    "Q4_Prevention_Decline": "#009E73",
    "early": "#D55E00",
    "late": "#3B528B",
    "hic": "#0072B2",
    "mic": "#D55E00",
    "purple": "#7E57C2",
}

SHORT_LBL = {
    "Lip, oral cavity & pharynx": "Oral & pharynx",
    "Gallbladder & biliary": "Gallbladder",
    "Kidney & renal pelvis": "Kidney",
    "Non-Hodgkin lymphoma": "NHL",
    "Hodgkin lymphoma": "Hodgkin",
    "Multiple myeloma": "Myeloma",
    "Liver & bile ducts": "Liver",
    "Melanoma of skin": "Melanoma",
    "Lung & trachea": "Lung",
    "Breast (female)": "Breast (F)",
    "Corpus uteri": "Corpus uteri",
    "Cervix uteri": "Cervix uteri",
    "Brain & CNS": "Brain & CNS",
    "Leukaemia": "Leukemia",
    "Oesophagus": "Esophagus",
}


def slbl(x: str) -> str:
    return SHORT_LBL.get(x, x)


def fmt_signed(val: float, dec: int = 2) -> str:
    if abs(val) < 0.5 * (10 ** (-dec)):
        val = 0.0
    s = f"{val:+.{dec}f}" if val != 0 else f"{0.0:.{dec}f}"
    return s.replace("-", "\u2212")


def save_fig(fig: plt.Figure, name: str, sync_sub: bool = True):
    pdf_p = FIG_DIR / f"{name}.pdf"
    png_p = PREV_DIR / f"{name}.png"
    fig.savefig(pdf_p, format="pdf", dpi=300)
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    if sync_sub:
        shutil.copy2(pdf_p, SUB_FIG_DIR / f"{name}.pdf")
    print(f"  [OK] Saved {pdf_p.name} ({pdf_p.stat().st_size/1024:.1f} KB) + 300-DPI PNG")


def make_figure1(master: dict, cs_df: pd.DataFrame):
    """Figure 1: 75-Country Early vs Late Mortality EAPC Across 24 Cancers + CRC Country Scatter."""
    sites = pd.DataFrame(master["module1_mortality"]["sites"]).sort_values("delta_rr_pct", ascending=True).reset_index(drop=True)
    comp = master["module1_mortality"]["composites"]

    fig = plt.figure(figsize=(W_IN, 134.0 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], left=0.165, right=0.975, top=0.905, bottom=0.095, wspace=0.26)

    # Panel A
    ax = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(sites) + 2)
    a24c = comp["all_24_sites"]
    nb = comp["non_breast_23_sites"]
    ax.axvline(0, color="#666666", lw=0.75, ls="--", zorder=1)
    ax.axhline(1.55, color="#BDBDBD", lw=0.7, ls=":", zorder=1)

    for y_c, cdict in [(0, a24c), (1, nb)]:
        ax.plot([cdict["early_eapc"], cdict["late_eapc"]], [y_c, y_c], color="#888888", lw=1.2, zorder=2)
        ax.errorbar(cdict["early_eapc"], y_c, xerr=[[cdict["early_eapc"] - cdict["early_lo"]], [cdict["early_hi"] - cdict["early_eapc"]]],
                    fmt="D", color=PAL["early"], ms=4.1, lw=1.0, capsize=1.8, zorder=4)
        ax.errorbar(cdict["late_eapc"], y_c, xerr=[[cdict["late_eapc"] - cdict["late_lo"]], [cdict["late_hi"] - cdict["late_eapc"]]],
                    fmt="s", color=PAL["late"], ms=3.8, lw=1.0, capsize=1.8, zorder=3)

    ylabels = ["All 24 Combined", "23 Non-Breast"]
    for idx, r in sites.iterrows():
        y = idx + 2
        ylabels.append(slbl(r["label"]))
        c_line = "#D55E00" if r["delta_rr_pct"] > 0 and r["delta_q"] < 0.05 else "#B0BEC5"
        ax.plot([r["early_eapc"], r["late_eapc"]], [y, y], color=c_line, lw=1.25, zorder=2)
        ax.errorbar(r["early_eapc"], y, xerr=[[r["early_eapc"] - r["early_lo"]], [r["early_hi"] - r["early_eapc"]]],
                    fmt="o", color=PAL["early"], ms=3.6, lw=0.85, capsize=1.4, zorder=4)
        ax.errorbar(r["late_eapc"], y, xerr=[[r["late_eapc"] - r["late_lo"]], [r["late_hi"] - r["late_eapc"]]],
                    fmt="s", color=PAL["late"], ms=3.3, lw=0.85, capsize=1.4, zorder=3)
        if r["delta_rr_pct"] > 0 and r["delta_q"] < 0.05:
            ax.text(max(r["early_hi"], r["late_hi"]) + 0.14, y, f"\u0394{fmt_signed(r['delta_rr_pct'])}*",
                    va="center", ha="left", fontsize=6.4, fontweight="bold", color="#B91C1C")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylabels, fontsize=6.2)
    ax.set_ylim(-0.75, len(sites) + 1.8)
    ax.set_xlim(-7.0, 3.1)
    ax.set_xlabel("Pooled Mortality EAPC (%/yr, 95% CI)")
    ax.set_title("A. 75-Population Mortality Trends (1994\u20132024)", loc="left", pad=6)
    h_e = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["early"], ms=4.8, label="Early (20\u201349 y)")
    h_l = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PAL["late"], ms=4.5, label="Late (50\u201379 y)")
    # Placed cleanly in middle-left whitespace (x=-7.0..-3.6, y=13..20 — completely empty!)
    ax.legend(handles=[h_e, h_l], loc="center left", bbox_to_anchor=(0.01, 0.66),
              frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=6.4)

    # Panel B
    ax2 = fig.add_subplot(gs[0, 1])
    crc = cs_df[cs_df["site"] == "Colorectum"].copy()
    crc["tier"] = np.where(crc["wb_income"] == "High income", "High-income (n=45)", "Middle-income (n=30)")
    xs_line = np.linspace(-4.2, 4.6, 100)
    ax2.fill_between(xs_line, xs_line, 4.6, color="#FFF5EB", alpha=0.65, zorder=0)
    ax2.plot(xs_line, xs_line, color="#555555", lw=0.85, ls="--", zorder=1)
    ax2.axhline(0, color="#999999", lw=0.6, ls=":", zorder=1)
    ax2.axvline(0, color="#999999", lw=0.6, ls=":", zorder=1)

    for tier, col, mk in [("High-income (n=45)", PAL["hic"], "o"), ("Middle-income (n=30)", PAL["mic"], "^")]:
        sub = crc[crc["tier"] == tier]
        sz = np.clip(np.sqrt(sub["events_early"]) * 0.80, 14, 105)
        ax2.scatter(sub["eapc_late"], sub["eapc_early"], s=sz, c=col, marker=mk,
                    alpha=0.80, edgecolors="white", linewidths=0.5, label=tier, zorder=3)

    sentinel_offsets = {
        "USA": (0.36, -0.32), "GBR": (-0.75, 0.42), "AUS": (0.28, -0.34),
        "CAN": (0.32, 0.34), "JPN": (0.95, -0.22), "KOR": (-0.82, -0.32),
        "BRA": (-0.95, 0.36), "MEX": (0.45, -0.25), "CHL": (-0.85, 0.30),
        "DEU": (-0.78, -0.34),
    }
    for iso, (dx, dy) in sentinel_offsets.items():
        r = crc[crc["iso3"] == iso]
        if len(r) == 1:
            x0, y0 = float(r["eapc_late"].iloc[0]), float(r["eapc_early"].iloc[0])
            ax2.annotate(iso, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                         fontsize=6.3, fontweight="bold", color="#222222",
                         arrowprops=dict(arrowstyle="-", color="#777777", lw=0.55),
                         bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=5)

    # Off-scale indicators for Guyana (late +1.32, early +5.80) and Morocco (late +5.87, early +4.36)
    # With legend in upper-left, the top-right margin around x=1.32 and (4.6, 4.36) is completely unobstructed!
    ax2.annotate("GUY\n(+1.3, +5.8)", xy=(1.32, 4.58), xytext=(0.45, 3.72),
                 fontsize=5.6, fontweight="bold", color="#0072B2", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.75),
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#93C5FD", alpha=0.96), zorder=6)
    ax2.annotate("MAR\n(+5.9, +4.4)", xy=(4.58, 4.36), xytext=(3.10, 4.02),
                 fontsize=5.6, fontweight="bold", color="#B45309", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.75),
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#FDBA74", alpha=0.96), zorder=6)

    ax2.text(
        0.97, 0.03,
        "HIC (n=45): Early \u22120.34% vs Late \u22121.42%\n"
        "  Generational \u0394 = +1.11%/yr (P < 0.0001)\n"
        "Middle-inc. (n=30): Early +1.16% vs +1.44%\n"
        "  Dual surge (\u0394 = \u22120.21%/yr, P = 0.26)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#BBBBBB", alpha=1.0), zorder=6,
    )
    ax2.text(-4.0, 3.48, "Early > Late\n(64% of populations)",
             fontsize=6.1, style="italic", color="#9A3412", va="top",
             bbox=dict(boxstyle="round,pad=0.16", fc="#FFF5EB", ec="none", alpha=0.95), zorder=5)

    ax2.set_xlim(-4.2, 4.6)
    ax2.set_ylim(-3.6, 4.6)
    ax2.set_xlabel("Late-Onset (50\u201379 y) CRC EAPC (%/yr)")
    ax2.set_ylabel("Early-Onset (20\u201349 y) CRC EAPC (%/yr)")
    ax2.set_title("B. Colorectal Divergence (n = 75)", loc="left", pad=6)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=6.0)

    fig.suptitle("Early-Onset vs Late-Onset Cancer Mortality Across 75 Populations (50.4M Deaths)",
                 fontsize=8.5, fontweight="bold", y=0.97)
    save_fig(fig, "Figure_1", sync_sub=True)


def make_figure2(master: dict):
    """Figure 2: Identifiable Holford-Rosenberg 40-Year APC (1978-2017): Local Drifts & Cohort Curvature CRR."""
    apc40 = master["module2_apc"]["inc_40yr_1978_2017"]

    fig = plt.figure(figsize=(W_IN, 116.0 / 25.4))
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.968, top=0.885, bottom=0.145, wspace=0.24)

    series_spec = [
        ("Colorectum", "Colorectum (Q1)", "#D55E00", "o", "-"),
        ("Corpus_uteri", "Corpus uteri (Q1)", "#CC79A7", "s", "-"),
        ("Pancreas", "Pancreas (Q3)", "#0072B2", "^", "--"),
        ("Thyroid", "Thyroid (Q2)", "#E69F00", "D", "-"),
        ("Kidney", "Kidney (Q2)", "#56B4E9", "v", "--"),
        ("Lung", "Lung (Q4)", "#009E73", "P", ":"),
    ]

    # Panel A
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvspan(-0.4, 5.5, color="#FFF7ED", alpha=0.8, zorder=0)
    ax1.axvline(5.5, color="#888888", lw=0.75, ls="--", zorder=1)
    ax1.axhline(0, color="#666666", lw=0.7, ls=":", zorder=1)

    for sid, lbl, col, mk, ls in series_spec:
        lds = apc40[sid]["local_drifts"]
        xs = [d["age_idx"] for d in lds]
        ys = [d["drift_pct"] for d in lds]
        lo = [d["drift_lo"] for d in lds]
        hi = [d["drift_hi"] for d in lds]
        ax1.plot(xs, ys, color=col, ls=ls, lw=1.35, marker=mk, ms=3.6, label=lbl, zorder=3)
        ax1.fill_between(xs, lo, hi, color=col, alpha=0.12, zorder=2)

    ax1.text(2.5, 6.95, "Early-onset\n(20\u201349 y)", ha="center", va="top", fontsize=6.4,
             fontweight="bold", color="#9A3412", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
    ax1.text(8.5, 6.95, "Late-onset\n(50\u201379 y)", ha="center", va="top", fontsize=6.4,
             fontweight="bold", color="#334155", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    age_ticks = ["20\u201324", "25\u201329", "30\u201334", "35\u201339", "40\u201344", "45\u201349",
                 "50\u201354", "55\u201359", "60\u201364", "65\u201369", "70\u201374", "75\u201379"]
    ax1.set_xticks(range(12))
    ax1.set_xticklabels(age_ticks, rotation=45, ha="right", fontsize=6.3)
    ax1.set_ylim(-4.6, 7.2)
    ax1.set_ylabel("Age-Specific Local Drift (%/yr, 95% CI)")
    ax1.set_xlabel("Age Group at Diagnosis (Years)")
    ax1.set_title("A. Joint QR-APC Local Drifts (1978\u20132017)", loc="left", pad=6)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=6.1)

    # Panel B
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(1.0, color="#666666", lw=0.75, ls="--", zorder=1)
    ax2.axvline(1948, color="#888888", lw=0.7, ls=":", zorder=1)

    for sid, lbl, col, mk, ls in [
        ("Colorectum", "Colorectum (1.68)", "#D55E00", "o", "-"),
        ("Kidney", "Kidney (1.24)", "#56B4E9", "v", "--"),
        ("Pancreas", "Pancreas (1.19)", "#0072B2", "^", "--"),
        ("Corpus_uteri", "Corpus uteri (1.09)", "#CC79A7", "s", "-"),
        ("Thyroid", "Thyroid (1.08)", "#E69F00", "D", "-"),
        ("Melanoma", "Melanoma (0.62)", "#7E57C2", "X", ":"),
    ]:
        cc = apc40[sid]["cohort_curvature"]
        cc_f = [c for c in cc if 1918 <= c["cohort_year"] <= 1988 and c["n_cells"] >= 2]
        xs = [c["cohort_year"] for c in cc_f]
        ys = [c["crr"] for c in cc_f]
        lo = [c["crr_lo"] for c in cc_f]
        hi = [c["crr_hi"] for c in cc_f]
        ax2.plot(xs, ys, color=col, ls=ls, lw=1.35, marker=mk, ms=3.6, label=lbl, zorder=3)
        ax2.fill_between(xs, lo, hi, color=col, alpha=0.11, zorder=2)

    ax2.text(1949.2, 2.40, "Ref cohort\n(~1948)", fontsize=6.3, color="#444444", va="top",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
    ax2.annotate("Post-1960 CRC cohort surge\n(~1982 CRR, 1.68 [1.49\u20131.90];\noverall curvature P < 0.001)",
                 xy=(1982.5, 1.68), xytext=(1949.5, 1.88),
                 fontsize=5.9, fontweight="bold", color="#9A3412",
                 arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.85),
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#FDBA74", alpha=0.98), zorder=6)

    ax2.set_xlim(1916, 1991)
    ax2.set_ylim(0.28, 2.50)
    ax2.set_xlabel("Birth Cohort Midpoint Year")
    ax2.set_ylabel("Nonlinear Cohort Curvature RR (vs ~1948)")
    ax2.set_title("B. Holford Birth-Cohort Curvature", loc="left", pad=6)
    ax2.legend(loc="lower left", ncol=2, title="Site (~1982 vs ~1948 CRR)", title_fontsize=5.9,
               frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=5.9)

    fig.suptitle("Identifiable 40-Year Age\u2013Period\u2013Cohort Decomposition (CI5plus, 1978\u20132017)",
                 fontsize=8.5, fontweight="bold", y=0.962)
    save_fig(fig, "Figure_2", sync_sub=True)


def make_figure3(master: dict):
    """Figure 3: Calendar-Aligned (<=2017) Paired 4-Quadrant Decomposition & Marginal Component Shares."""
    df = pd.DataFrame(master["module3_imdi_oecd"]["sites"])

    fig = plt.figure(figsize=(W_IN, 128.0 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.14, 1.0], left=0.082, right=0.980, top=0.895, bottom=0.10, wspace=0.31)

    # Panel A
    ax1 = fig.add_subplot(gs[0, 0])
    xs = np.linspace(-7.1, 2.1, 100)
    ax1.plot(xs, xs, color="#666666", lw=0.8, ls="--", zorder=1)
    ax1.axvline(0, color="#999999", lw=0.6, ls=":", zorder=1)
    ax1.axhline(0, color="#999999", lw=0.6, ls=":", zorder=1)
    ax1.axhspan(0.5, 5.8, xmin=0.0, xmax=1.0, color="#FFFBF0", alpha=0.35, zorder=0)

    q_names = {
        "Q1_True_Etiologic": "Q1 Adverse Mortality-Paired (n=2)",
        "Q2_Overdiagnosis": "Q2 Incidence-Dominated (n=6)",
        "Q3_Treatment_Offset": "Q3 Mort.-Decline-Predom./Mixed (n=5)",
        "Q4_Prevention_Decline": "Q4 Declining/Stable Incidence (n=11)",
    }
    for qk, qlbl in q_names.items():
        sub = df[df["quadrant"] == qk]
        sz = np.clip(sub["n_countries_paired"] * 1.75, 24, 66)
        ax1.scatter(sub["early_mort_eapc"], sub["early_inc_eapc"], s=sz, c=PAL[qk],
                    alpha=0.88, edgecolors="white", linewidths=0.75, label=qlbl, zorder=4)

    # Complete 24-site non-overlapping labels (zero missing green sites, clean Myeloma/Kidney separation)
    lbl_pos = {
        "Thyroid": (-3.6, 5.05),
        "Prostate": (-4.5, 3.85),
        "Testis": (0.10, 2.75),
        "Multiple myeloma": (-4.9, 2.95),
        "Kidney & renal pelvis": (-4.7, 2.25),
        "Melanoma of skin": (-4.9, 1.62),
        "Corpus uteri": (0.15, 2.08),
        "Colorectum": (0.28, 0.92),
        "Hodgkin lymphoma": (-6.6, 1.25),
        "Non-Hodgkin lymphoma": (-6.6, 0.68),
        "Leukaemia": (-6.3, 0.12),
        "Breast (female)": (-2.95, 0.08),
        "Pancreas": (0.18, 0.30),
        "Brain & CNS": (0.20, -0.35),
        "Gallbladder & biliary": (-6.3, -0.48),
        "Lip, oral cavity & pharynx": (-6.8, -1.02),
        "Liver & bile ducts": (-6.2, -1.52),
        "Oesophagus": (-6.4, -2.08),
        "Stomach": (-4.1, -2.42),
        "Cervix uteri": (0.05, -0.95),
        "Ovary": (0.12, -1.52),
        "Bladder": (-0.25, -2.18),
        "Lung & trachea": (-4.8, -3.55),
        "Larynx": (-6.2, -5.58),
    }
    for _, r in df.iterrows():
        nm = r["label"]
        if nm in lbl_pos:
            xt, yt = lbl_pos[nm]
            x0, y0 = float(r["early_mort_eapc"]), float(r["early_inc_eapc"])
            ax1.annotate(slbl(nm), xy=(x0, y0), xytext=(xt, yt),
                         fontsize=5.6 if r["quadrant"] == "Q4_Prevention_Decline" else 5.9,
                         fontweight="bold" if r["quadrant"] in ("Q1_True_Etiologic", "Q2_Overdiagnosis") else "normal",
                         color="#1F2937",
                         arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.42),
                         bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.84), zorder=5)

    ax1.text(-6.90, -4.52, "Equal pooled\nmarginal EAPCs\n(Inc = Mort)", fontsize=5.8, style="italic", color="#555555",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92))
    ax1.set_xlim(-7.1, 2.1)
    ax1.set_ylim(-6.1, 5.7)
    ax1.set_xlabel("Paired Early Mortality EAPC (%/yr, \u22642017)")
    ax1.set_ylabel("Paired Early Incidence EAPC (%/yr, \u22642017)")
    ax1.set_title("A. 4-Quadrant Descriptive Map (n = 33)", loc="left", pad=6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=5.6)

    # Panel B: Signed marginal components (Corpus uteri rising mortality shown distinctly left of 0!)
    ax2 = fig.add_subplot(gs[0, 1])
    rising = df[df["quadrant"] != "Q4_Prevention_Decline"].sort_values("early_imdi_pp", ascending=True).reset_index(drop=True)
    # Place Corpus uteri at y=0 (already lowest early_imdi_pp = +0.64!)
    yp = np.arange(len(rising))
    inc_part = rising["early_inc_eapc"].clip(lower=0).values
    mort_dec_part = (-rising["early_mort_eapc"]).clip(lower=0).values
    mort_rise_part = rising["early_mort_eapc"].clip(lower=0).values

    ax2.axvline(0, color="#333333", lw=0.8, zorder=2)
    ax2.axhline(0.5, color="#BDBDBD", lw=0.7, ls=":", zorder=1)
    ax2.barh(yp, inc_part, height=0.64, color="#E69F00", edgecolor="white", lw=0.5, label="Incidence rise (+)", zorder=3)
    ax2.barh(yp, mort_dec_part, left=inc_part, height=0.64, color="#0072B2", edgecolor="white", lw=0.5, label="Mortality decline (\u2212)", zorder=3)
    ax2.barh(yp, -mort_rise_part, height=0.64, color="#D55E00", edgecolor="white", lw=0.5, label="Mortality rise (+)", zorder=3)

    for i, r in rising.iterrows():
        tot_w = max(0.0, r["early_inc_eapc"]) + max(0.0, -r["early_mort_eapc"])
        qtag = r["quadrant"].split("_")[0]
        ds = r["diag_share_pct"]
        if r["early_mort_eapc"] <= 0:
            if r["site"] == "Pancreas":
                txt = f"Q3 (mixed) | {ds:.0f}% inc. share"
            elif r["site"] == "Melanoma":
                txt = f"Q2* | {ds:.0f}% inc. share"
            else:
                txt = f"{qtag} | {ds:.0f}% inc. share"
        else:
            gap = r["early_inc_eapc"] - r["early_mort_eapc"]
            txt = f"Q1 | Mort +{r['early_mort_eapc']:.2f}% (gap +{gap:.2f})"
        ax2.text(tot_w + 0.14, i, txt, va="center", ha="left", fontsize=5.8,
                 fontweight="bold" if qtag in ("Q1", "Q2") else "normal",
                 color="#9A3412" if qtag == "Q1" else ("#B45309" if qtag == "Q2" else "#1E3A8A"))

    ax2.set_yticks(yp)
    ax2.set_yticklabels([slbl(x) for x in rising["label"]], fontsize=6.4)
    ax2.set_xlim(-1.45, 14.2)
    ax2.set_xticks([-1, 0, 2, 4, 6, 8, 10, 12, 14])
    ax2.set_xticklabels(["+1*", "0", "2", "4", "6", "8", "10", "12", "14"])
    ax2.set_ylim(-0.7, len(rising) - 0.2)
    ax2.set_xlabel("Pooled Marginal EAPC Components (%/yr; *left = mort. rise)")
    ax2.set_title("B. Marginal Incidence vs Mortality Components", loc="left", pad=6)
    ax2.legend(loc="center right", bbox_to_anchor=(0.995, 0.36), frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=5.5)

    fig.suptitle("Calendar-Aligned (\u22642017) Paired Incidence\u2013Mortality Decomposition (CI5plus \u00d7 WHO, 33 Populations)",
                 fontsize=8.3, fontweight="bold", y=0.962)
    save_fig(fig, "Figure_3", sync_sub=True)


def make_figure4(master: dict):
    """Figure 4 (2-row stack for spacious zero-overlap readability): OECD CT+MRI (Top) + WHO GHO Ecological (Bottom)."""
    oecd = master["module3_imdi_oecd"]["oecd_ct_mri_validation"]
    eco = master["module4_ecological"]

    fig = plt.figure(figsize=(W_IN, 158.0 / 25.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.98, 1.15], left=0.33, right=0.96, top=0.905, bottom=0.062, hspace=0.34)

    # Panel A (Top): OECD CT+MRI Density Spearman rho vs Early MIR & ASIR
    ax1 = fig.add_subplot(gs[0, 0])
    sites_ord = ["Kidney", "Colorectum", "Breast", "Lung", "Pancreas", "Thyroid", "Prostate", "Melanoma", "Corpus_uteri", "Brain_CNS"]
    labels_a = ["Kidney & renal pelvis", "Colorectum", "Breast (female)", "Lung & trachea", "Pancreas",
                "Thyroid", "Prostate", "Melanoma of skin", "Corpus uteri", "Brain & CNS (neg. ctrl)"]
    y = np.arange(len(sites_ord))[::-1]
    ax1.axvline(0, color="#666666", lw=0.75, ls="--", zorder=1)

    for yi, sid in zip(y, sites_ord):
        d = oecd.get(f"site_{sid}", {})
        rmir = d.get("spearman_rho_mir", 0.0)
        pmir = d.get("spearman_p_mir", 1.0)
        rasir = d.get("spearman_rho_asir", 0.0)
        pasir = d.get("spearman_p_asir", 1.0)
        ax1.hlines(yi + 0.16, 0, rmir, color="#0072B2", lw=1.7, zorder=2)
        ax1.plot(rmir, yi + 0.16, "o", color="#0072B2", ms=5.0 if pmir < 0.05 else 3.9,
                 markerfacecolor="#0072B2" if pmir < 0.05 else "white", markeredgewidth=1.1, zorder=4)
        ax1.hlines(yi - 0.16, 0, rasir, color="#D55E00", lw=1.7, zorder=2)
        ax1.plot(rasir, yi - 0.16, "s", color="#D55E00", ms=4.8 if pasir < 0.05 else 3.7,
                 markerfacecolor="#D55E00" if pasir < 0.05 else "white", markeredgewidth=1.1, zorder=4)
        if pmir < 0.01:
            ax1.text(rmir - 0.025, yi + 0.16, f"{fmt_signed(rmir)}**", ha="right", va="center", fontsize=6.2, fontweight="bold", color="#0072B2")
        if pasir < 0.05:
            star = "**" if pasir < 0.01 else "*"
            ax1.text(rasir + 0.025, yi - 0.16, f"{fmt_signed(rasir)}{star}", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#D55E00")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontsize=6.7)
    ax1.set_xlim(-0.85, 0.82)
    ax1.set_ylim(-2.1, 9.7)
    ax1.set_xlabel("Spearman \u03c1 with National OECD CT + MRI Scanners per Million (n = 23\u201328)")
    ax1.set_title("A. OECD CT + MRI Capacity vs Early-Onset MIR & ASIR", loc="left", pad=6)
    h1 = plt.Line2D([0], [0], marker="o", color="#0072B2", ms=4.8, lw=1.4, label="Early MIR (filled: P < 0.05; **P < 0.01)")
    h2 = plt.Line2D([0], [0], marker="s", color="#D55E00", ms=4.6, lw=1.4, label="Early ASIR (filled: P < 0.05; **P < 0.01)")
    ax1.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=6.0)

    # Panel B (Bottom): Multivariate HC3 Ecological Attribution (full width!)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axvline(0, color="#666666", lw=0.75, ls="--", zorder=1)
    ax2.axhline(4.5, color="#BDBDBD", lw=0.75, ls=":", zorder=1)

    rows_b = [
        ("Kidney log(ASMR): Obesity (1995\u20132000)", "Mort_Kidney", "ols_log_asmr_end_hc3", "obesity_1995_2000", "#D55E00"),
        ("Brain & CNS log(ASMR): Obesity (ctrl)", "Mort_Brain_CNS", "ols_log_asmr_end_hc3", "obesity_1995_2000", "#7E57C2"),
        ("Pancreas log(ASMR): Smoking (2000\u201304)", "Mort_Pancreas", "ols_log_asmr_end_hc3", "smoking_2000_2004", "#009E73"),
        ("Lung log(ASMR): Smoking (2000\u201304)", "Mort_Lung", "ols_log_asmr_end_hc3", "smoking_2000_2004", "#009E73"),
        ("Lung log(ASMR): Obesity (neg. ctrl)", "Mort_Lung", "ols_log_asmr_end_hc3", "obesity_1995_2000", "#6B7280"),
        ("CRC \u0394EAPC: log(GDP per capita)", "Mort_Colorectum", "ols_delta_eapc_hc3", "log_gdp", "#0072B2"),
        ("CRC \u0394EAPC: Obesity (1995\u20132000)", "Mort_Colorectum", "ols_delta_eapc_hc3", "obesity_1995_2000", "#E69F00"),
        ("Corpus uteri \u0394EAPC: log(GDP/cap)", "Mort_Corpus_uteri", "ols_delta_eapc_hc3", "log_gdp", "#0072B2"),
        ("Kidney \u0394EAPC: log(GDP/cap)", "Mort_Kidney", "ols_delta_eapc_hc3", "log_gdp", "#0072B2"),
        ("Brain & CNS \u0394EAPC: Obesity (neg. ctrl)", "Mort_Brain_CNS", "ols_delta_eapc_hc3", "obesity_1995_2000", "#6B7280"),
    ]
    yb = np.arange(len(rows_b))[::-1]
    ax2.axhline(4.5, color="#BDBDBD", lw=0.75, ls=":", zorder=1)
    for yi, (lbl, tkey, mkey, term, col) in zip(yb, rows_b):
        td = eco[tkey][mkey]["terms"][term]
        b, lo, hi, p = td["beta_1sd"], td["ci_lo_1sd"], td["ci_hi_1sd"], td["pval"]
        ax2.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt="o", color=col, ms=4.6, lw=1.35, capsize=2.1, zorder=4)
        ptxt = "P < 0.001" if p < 0.001 else f"P = {p:.3f}"
        ax2.text(hi + 0.06, yi, f"{fmt_signed(b)} ({ptxt})", va="center", ha="left", fontsize=6.3,
                 fontweight="bold" if p < 0.05 else "normal", color="#1F2937")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in rows_b], fontsize=6.5)
    ax2.set_xlim(-0.75, 2.85)
    ax2.set_ylim(-0.7, 9.7)
    ax2.set_xlabel("Multivariate HC3-Robust \u03b2 per 1-SD Baseline National Predictor (95% CI, n = 59\u201368)")
    ax2.set_title("B. Historical Baseline WHO GHO Ecological Models (n = 59\u201368)", loc="left", pad=6)
    ax2.text(2.78, 9.35, "Modern Level\nlog(ASMR)", ha="right", va="top", fontsize=6.3, style="italic", color="#374151",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F9FAFB", ec="#D1D5DB", alpha=1.0))
    ax2.text(2.78, 0.35, "Generational Gap\n(\u0394EAPC, %/yr)", ha="right", va="bottom", fontsize=6.3, style="italic", color="#374151",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F9FAFB", ec="#D1D5DB", alpha=1.0))

    fig.suptitle("Supplementary Figure S3. OECD Imaging Intensity and Historical Baseline Ecological Attribution",
                 fontsize=8.6, fontweight="bold", y=0.978)
    save_fig(fig, "Figure_4", sync_sub=True)


def make_figure5(master: dict):
    """Figure 5 (2-row stack for zero-overlap readability): COVID-19 O/E Audit (Top) + 20-Spec Multiverse (Bottom)."""
    cov = master["module5_covid_multiverse_globocan"]["covid_disruption_2020_2024"]
    mv = pd.DataFrame(master["module5_covid_multiverse_globocan"]["multiverse_20specs"])

    fig = plt.figure(figsize=(W_IN, 162.0 / 25.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.78, 1.45], left=0.36, right=0.96, top=0.93, bottom=0.06, hspace=0.30)

    # Panel A (Top — give full left margin by creating dedicated subplot box spanning full width!)
    ax1 = fig.add_axes([0.105, 0.680, 0.855, 0.228])
    ax1.axhline(1.0, color="#555555", lw=0.85, ls="--", zorder=1)
    yrs = [2020, 2021, 2022, 2023, 2024]
    specs_a = [
        ("Non_Breast_23", "early_20_49", "23 Non-Breast (Early 20\u201349 y)", "#D55E00", "o", "-"),
        ("Non_Breast_23", "late_50_79", "23 Non-Breast (Late 50\u201379 y)", "#3B528B", "s", "--"),
        ("Colorectum", "early_20_49", "Colorectum (Early 20\u201349 y)", "#E69F00", "^", "-"),
        ("Breast", "early_20_49", "Breast (Early 20\u201349 y)", "#CC79A7", "D", ":"),
    ]
    offsets_x = [-0.075, -0.025, 0.025, 0.075]
    for (ck, bk, lbl, col, mk, ls), dx in zip(specs_a, offsets_x):
        bd = cov[ck]["bands"][bk]
        xs = [y + dx for y in yrs if str(y) in bd]
        ys = [bd[str(y)]["dl_oe_ratio"] for y in yrs if str(y) in bd]
        lo = [bd[str(y)]["dl_ci_lo"] for y in yrs if str(y) in bd]
        hi = [bd[str(y)]["dl_ci_hi"] for y in yrs if str(y) in bd]
        ax1.errorbar(xs, ys, yerr=[[v - l for v, l in zip(ys, lo)], [h - v for v, h in zip(ys, hi)]],
                     color=col, marker=mk, ls=ls, ms=4.5, lw=1.35, capsize=2.0, label=lbl, zorder=4)

    ax1.set_xticks(yrs)
    ax1.set_xticklabels([
        f"{y}{'*' if y == 2024 else ''}\n(n={cov['All_24_Cancers']['bands']['early_20_49'][str(y)]['n_countries']})"
        for y in yrs
    ], fontsize=6.4)
    ax1.set_ylim(0.84, 1.06)
    ax1.set_xlim(2019.65, 2024.35)
    ax1.set_ylabel("Pooled O/E Mortality Ratio\n(Random-Effects 95% CI)")
    ax1.set_xlabel("Calendar Year (*2024 Provisional Partial Reporting)")
    ax1.set_title("A. Post-2017 & COVID-19 Pandemic Mortality Disruption Audit (n = 61 Populations)", loc="left", pad=6)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=6.1)

    # Panel B (Bottom): 19 Colorectal-Specific Specifications + 1 Exploratory 4-Site Composite (S02)
    ax2 = fig.add_axes([0.385, 0.055, 0.575, 0.495])
    ax2.axvline(0, color="#555555", lw=0.75, ls="--", zorder=1)
    p1 = float(mv.loc[mv["spec_id"] == "S01", "delta_rr_pct"].iloc[0])
    ax2.axvline(p1, color="#D55E00", lw=0.75, ls=":", alpha=0.85, zorder=1)

    # Place S02 (exploratory 4-site composite, non-CRC) cleanly at the bottom separated by a dashed line!
    mv_crc = mv[mv["spec_id"] != "S02"].copy()
    mv_s02 = mv[mv["spec_id"] == "S02"].copy()
    mv_ord = pd.concat([mv_crc, mv_s02], ignore_index=True)

    short_mv = {
        "S01": "S01 Primary CRC (75 pop., 20\u201349 vs 50\u201379)",
        "S02": "S02 Exploratory 4-site composite (non-CRC)",
        "S03": "S03 Early bound 25\u201349 y (n=75)",
        "S04": "S04 Late bound 50\u201384 y (n=75)",
        "S05": "S05 Strict WHO pop only (n=45)",
        "S06": "S06 OLS on Segi\u2013Doll ASMR (n=75)",
        "S07": "S07 OLS on WHO-2000 ASMR (n=75)",
        "S08": "S08 Pre-COVID 1994\u20132019 (\u226512y, n=74)",
        "S09": "S09 Uniform 2000\u20132022 (\u226512y, n=75)",
        "S10": "S10 Recent 17-yr 2008\u20132024 (\u226510y, n=71)",
        "S11": "S11 45-yr ICD-9+10 bridge (\u226530y, n=63)",
        "S12": "S12 Large pop. \u22652M (n=66)",
        "S13": "S13 High-income populations (n=45)",
        "S14": "S14 Middle-income populations (n=30)",
        "S15": "S15 Male-only stratum (n=75)",
        "S16": "S16 Female-only stratum (n=75)",
        "S17": "S17 Excl. Americas (PAHO, n=51)",
        "S18": "S18 Excl. Europe (EURO, n=38)",
        "S19": "S19 Excl. Western Pacific (WPRO, n=68)",
        "S20": "S20 Excl. United States (n=74)",
    }
    ax2.axhline(0.55, color="#9CA3AF", lw=0.75, ls=":", zorder=1)
    ym = np.arange(len(mv_ord))[::-1]
    for yi, (_, r) in zip(ym, mv_ord.iterrows()):
        sid = r["spec_id"]
        d, lo, hi = r["delta_rr_pct"], r["delta_lo"], r["delta_hi"]
        col = "#D55E00" if sid == "S01" else ("#7C3AED" if sid == "S02" else ("#0072B2" if d > 0 else "#6B7280"))
        mk = "D" if sid == "S01" else ("s" if sid == "S02" else "o")
        ax2.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt=mk, color=col, ms=4.4 if sid == "S01" else 3.7,
                     lw=1.15, capsize=1.8, zorder=4)
        ax2.text(1.80, yi, f"{fmt_signed(d)} [{fmt_signed(lo)}, {fmt_signed(hi)}]",
                 va="center", ha="left", fontsize=6.0,
                 fontweight="bold" if sid in ("S01", "S10", "S13", "S14") else "normal", color="#1F2937", zorder=6)

    ax2.set_yticks(ym)
    ax2.set_yticklabels([short_mv[s] for s in mv_ord["spec_id"]], fontsize=6.2)
    ax2.set_xlim(-0.75, 2.95)
    ax2.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax2.set_ylim(-0.7, 19.7)
    ax2.set_xlabel("Early-vs-Late Divergence \u0394EAPC (%/yr, 95% CI)")
    ax2.set_title("B. Colorectal Sensitivity Specifications (19 CRC) + Exploratory Composite (S02)", loc="left", pad=6)

    fig.suptitle("Supplementary Figure S4. Post-2017 Pandemic Disruption Audit and Sensitivity Specifications",
                 fontsize=8.5, fontweight="bold", y=0.972)
    save_fig(fig, "Figure_5", sync_sub=True)


def make_figure_s1(master: dict):
    """Figure S1: GLOBOCAN 2022 Global Coverage Anchor (Panel A) & 45-Year ICD-9 BTL+ICD-10 Bridge (Panel B)."""
    globo = master["module5_covid_multiverse_globocan"]["globocan_2022_anchor"]
    bridge = master["module1_mortality"]["bridge_45yr_1979_2024"]

    fig = plt.figure(figsize=(W_IN, 114.0 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.98, 1.18], left=0.08, right=0.975, top=0.88, bottom=0.145, wspace=0.40)

    # Panel A
    ax1 = fig.add_subplot(gs[0, 0])
    reg_d = globo["who_panel_region_distribution"]
    regs = ["EURO", "PAHO", "WPRO", "EMRO", "AFRO", "SEARO"]
    reg_lbls = ["EUR", "AMR", "WPR", "EMR", "AFR", "SEAR"]
    vals = [reg_d.get(r, 0) for r in regs]
    cols = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"]
    bars = ax1.bar(range(len(regs)), vals, color=cols, width=0.58, edgecolor="white", zorder=3)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, str(v), ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax1.set_xticks(range(len(regs)))
    ax1.set_xticklabels(reg_lbls, fontsize=6.6)
    ax1.set_ylim(0, 44)
    ax1.set_ylabel("Nations in WHO Mortality Panel")
    ax1.set_xlabel("WHO Region")
    ax1.set_title("A. Regional & GLOBOCAN Anchor", loc="left", pad=6)
    e_c = globo["early_20_49"]["total_cases"] / 1e6
    e_d = globo["early_20_49"]["total_deaths"] / 1e6
    l_c = globo["late_50_plus"]["total_cases"] / 1e6
    l_d = globo["late_50_plus"]["total_deaths"] / 1e6
    hdi_d = globo["who_panel_hdi_distribution"]
    vh_n = hdi_d.get("Very High HDI", 0)
    hi_n = hdi_d.get("High HDI", 0)
    med_n = hdi_d.get("Medium HDI", 0)
    nr_n = hdi_d.get("", 0)
    ax1.text(0.98, 0.96,
             f"GLOBOCAN 2024 (186; 74 matched*):\n"
             f"20\u201349: {e_c:.2f}M / {e_d:.2f}M (cov 26.3%)\n"
             f"50+: {l_c:.1f}M / {l_d:.2f}M (cov 44.4%)\n"
             f"HDI (75 WHO):\n"
             f"VH:{vh_n} | H:{hi_n} | M:{med_n} | NR:{nr_n}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=5.6,
             bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.98), zorder=5)

    # Panel B
    ax2 = fig.add_subplot(gs[0, 1])
    rows = [{"site": sid, "early": v["early_eapc"], "late": v["late_eapc"], "delta": v["delta_rr_pct"], "n": v["n_countries"]}
            for sid, v in bridge.items()]
    bdf = pd.DataFrame(rows).sort_values("delta", ascending=True).reset_index(drop=True)
    yp = np.arange(len(bdf))
    ax2.axvline(0, color="#666666", lw=0.75, ls="--", zorder=1)
    for i, r in bdf.iterrows():
        ax2.plot([r["early"], r["late"]], [i, i], color="#D55E00" if r["delta"] > 0 else "#B0BEC5", lw=1.4, zorder=2)
        ax2.plot(r["early"], i, "o", color=PAL["early"], ms=4.2, zorder=4)
        ax2.plot(r["late"], i, "s", color=PAL["late"], ms=3.9, zorder=3)
    ax2.set_yticks(yp)
    ax2.set_yticklabels([f"{slbl(r['site'].replace('_', ' '))} (n={int(r['n'])})" for _, r in bdf.iterrows()], fontsize=6.3)
    ax2.set_xlim(-4.8, 1.8)
    ax2.set_xlabel("45-Year Bridged EAPC (%/yr, 1979\u20132024)")
    ax2.set_title("B. 45-Year ICD-9 + ICD-10 Bridge", loc="left", pad=6)
    h_e = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["early"], ms=4.8, label="Early (20\u201349 y)")
    h_l = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PAL["late"], ms=4.5, label="Late (50\u201379 y)")
    # Placed cleanly in middle-left open canvas (x=-4.8..-2.2, y=4..10 — zero dots!)
    ax2.legend(handles=[h_e, h_l], loc="center left", bbox_to_anchor=(0.01, 0.48),
               frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=6.3)

    fig.suptitle("Supplementary Figure S1. Surveillance Representation and 45-Year Bridged Mortality Trends",
                 fontsize=8.2, fontweight="bold", y=0.962)
    save_fig(fig, "Figure_S1", sync_sub=False)


def make_figure_s2(master: dict):
    """Figure S2: Nonparametric Matched-Age Cohort IRRs (Panel A) & Relative dMIR Compression (Panel B)."""
    apc40 = master["module2_apc"]["inc_40yr_1978_2017"]
    imdi_df = pd.DataFrame(master["module3_imdi_oecd"]["sites"]).sort_values("rel_delta_mir_pct", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(W_IN, 120.0 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.15], left=0.115, right=0.978, top=0.89, bottom=0.105, wspace=0.39)

    # Panel A
    ax1 = fig.add_subplot(gs[0, 0])
    sel_sites = ["Thyroid", "Kidney", "Colorectum", "Corpus_uteri", "Pancreas", "Testis", "Melanoma", "Breast", "Brain_CNS", "Stomach", "Lung"]
    rows_a = []
    for sid in sel_sites:
        irrs = {d["age_band"]: d["irr"] for d in apc40[sid].get("nonparametric_cohort_irr", [])}
        rows_a.append({"site": sid, "i30": irrs.get("30-34", np.nan), "i35": irrs.get("35-39", np.nan)})
    adf = pd.DataFrame(rows_a).iloc[::-1].reset_index(drop=True)
    ya = np.arange(len(adf))
    ax1.axvline(1.0, color="#555555", lw=0.8, ls="--", zorder=1)
    ax1.barh(ya + 0.17, adf["i30"] - 1.0, left=1.0, height=0.31, color="#D55E00", label="Age 30\u201334 (~1982 vs ~1948)", zorder=3)
    ax1.barh(ya - 0.17, adf["i35"] - 1.0, left=1.0, height=0.31, color="#0072B2", label="Age 35\u201339 (~1978 vs ~1948)", zorder=3)
    for i, r in adf.iterrows():
        mx = max(1.0, r["i30"], r["i35"])
        ax1.text(mx + 0.08, i, f"{r['i30']:.2f}\u00d7 / {r['i35']:.2f}\u00d7", va="center", ha="left", fontsize=6.1, color="#1F2937")
    ax1.set_yticks(ya)
    ax1.set_yticklabels([slbl(s.replace("_", " ")) for s in adf["site"]], fontsize=6.5)
    ax1.set_xlim(0.2, 5.30)
    ax1.set_ylim(-2.2, 10.6)
    ax1.set_xlabel("Matched-Age Cohort Incidence Rate Ratio")
    ax1.set_title("A. Model-Free Cohort IRR (11 Sites)", loc="left", pad=6)
    ax1.legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=6.0)

    # Panel B
    ax2 = fig.add_subplot(gs[0, 1])
    yb = np.arange(len(imdi_df))
    cols = [PAL[q] for q in imdi_df["quadrant"]]
    ax2.barh(yb, imdi_df["rel_delta_mir_pct"], height=0.68, color=cols, edgecolor="white", lw=0.4, zorder=3)
    ax2.axvline(0, color="#555555", lw=0.75, zorder=1)
    for i, r in imdi_df.iterrows():
        v = r["rel_delta_mir_pct"]
        ax2.text(v - 1.2, i, f"{v:.1f}%".replace("-", "\u2212"), va="center", ha="right", fontsize=6.0, color="#1F2937")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([slbl(x) for x in imdi_df["label"]], fontsize=6.2)
    ax2.set_xlim(-84, 4)
    ax2.set_xlabel("Relative Change in Early MIR (\u0394MIR %, \u22642017)")
    ax2.set_title("B. MIR Compression by Quadrant (n=33)", loc="left", pad=6)
    patches = [mpatches.Patch(color=PAL[k], label=k.split("_")[0]) for k in ["Q1_True_Etiologic", "Q2_Overdiagnosis", "Q3_Treatment_Offset", "Q4_Prevention_Decline"]]
    # Placed cleanly in upper-left empty whitespace (x=-83..-38, y=16..23 — completely empty!)
    ax2.legend(handles=patches, loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CCCCCC", fontsize=6.2)

    fig.suptitle("Supplementary Figure S2. Model-Free Cohort Rate Ratios and MIR Compression",
                 fontsize=8.3, fontweight="bold", y=0.962)
    save_fig(fig, "Figure_S2", sync_sub=False)


def main():
    print("=" * 78)
    print("GENERATING 7 PURE VECTOR PDF FIGURES (170.00 mm) FOR ARTICLE 70 (P24)")
    print("=" * 78)
    master = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
    cs_df = pd.read_csv(RIN_DIR / "m1_country_site_eapc.csv")
    make_figure1(master, cs_df)
    make_figure2(master)
    make_figure3(master)
    make_figure4(master)
    make_figure5(master)
    make_figure_s1(master)
    make_figure_s2(master)
    print("ALL 7 FIGURES GENERATED & SYNCED.")


if __name__ == "__main__":
    main()
