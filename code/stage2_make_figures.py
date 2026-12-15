#!/usr/bin/env python3
"""Publication-grade vector figures for Study (JAMA Surgery & Universal packages).

All outputs are single-page 170.0 mm wide vector PDFs with 100% embedded TrueType
Times New Roman / STIX typography, zero background gridlines, zero Type 3 fonts,
and plain-decimal log-axis ticks (>=6.5 pt minimum font size).
"""
import gzip
import json
import shutil
from functools import partial
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

TOOLKIT = (
    ". ///article/"
    "."
)
sys.path.insert(0, TOOLKIT)
import tnr_nogrid_mpl

tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "_WORK" / "03_results" / "master_results.json"
PRIM = BASE / "_WORK" / "01_raw_data" / "primary"
FIG_WORK = BASE / "_WORK" / "04_figures"
PREV = FIG_WORK / "previews"
FIG_UNI = BASE / "SUBMISSION" / "figures_universal" / "Figure"
FIG_JAMA = BASE / "SUBMISSION" / "figures_reach" / "Figure"
for d in (FIG_WORK, PREV, FIG_UNI, FIG_JAMA):
    d.mkdir(parents=True, exist_ok=True)

MM = 1.0 / 25.4
W = 170.0 * MM

# Okabe-Ito colorblind-safe clinical palette
NAVY = "#005A9C"
VERM = "#C84B00"
TEAL = "#008060"
GOLD = "#C78B00"
PLUM = "#8B2E6B"
SLATE = "#595959"
BLACK = "#000000"

plt.rcParams.update({
    "font.size": 7.8,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
})


def plain_log(v, _pos):
    if v <= 0:
        return ""
    if v >= 1000:
        return f"{v:,.0f}"
    if abs(v - round(v)) < 1e-6 and v >= 1:
        return str(int(round(v)))
    if abs(v - 0.25) < 1e-6:
        return "0.25"
    if abs(v - 0.5) < 1e-6:
        return "0.5"
    if abs(v - 0.1) < 1e-6:
        return "0.1"
    return f"{v:.3g}"


def comma_int(v, _pos):
    if abs(v) < 1e-6:
        return "0"
    return f"{int(round(v)):,}"


def use_plain_log(axis):
    axis.set_major_formatter(FuncFormatter(plain_log))
    axis.set_minor_formatter(NullFormatter())


def clean(ax, right_spine=False):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(right_spine)
    ax.tick_params(colors=BLACK, labelcolor=BLACK)
    for sp in ax.spines.values():
        sp.set_color(BLACK)


def tag(ax, letter, x=-0.10, y=1.06):
    ax.text(
        x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
        va="bottom", ha="left", color=BLACK, clip_on=False,
    )


def save_figure(fig, name, to_submission=True, *, pdf_names=None):
    # Write previews from the same Matplotlib figure. Leave unrelated PDFs untouched
    # when a correction is confined to a subset of panels.
    if pdf_names is None or name in pdf_names:
        work_pdf = FIG_WORK / f"{name}.pdf"
        fig.savefig(work_pdf, format="pdf")
        if to_submission:
            for dest in (FIG_UNI, FIG_JAMA):
                shutil.copy2(work_pdf, dest / work_pdf.name)
    fig.savefig(PREV / f"{name}.png", format="png", dpi=300)
    plt.close(fig)


def step_xy(block):
    xs = [pt["t_yr"] for pt in block["curve"]]
    ys = [pt["cif_pct"] for pt in block["curve"]]
    tmax = block.get("t_max_yr", xs[-1] if xs else 0)
    if xs and tmax > xs[-1]:
        xs.append(tmax)
        ys.append(ys[-1])
    return np.array(xs), np.array(ys)


def load_primary_surv_details():
    """Compute exact censoring times and numbers at risk from frozen raw regulatory extracts."""
    def load_gz(p):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)

    def parse_dt(s):
        if not s:
            return None
        s = str(s).strip()[:10]
        for fmt in ("%Y-%m-%d", "%Y%m%d"):
            try:
                return datetime.strptime(s, fmt)
            except Exception:
                pass
        return None

    pmas = load_gz(PRIM / "openfda_breast_device_all_pmas.json.gz")
    k510s = load_gz(PRIM / "stage1_all_510ks_complete.json.gz")
    rec_core = load_gz(PRIM / "openfda_breast_device_all_recalls.json.gz")
    cutoff = datetime(2026, 12, 9)

    pma_first, k_first = {}, {}
    for r in rec_core:
        dt = parse_dt(r.get("event_date_initiated"))
        for p in (r.get("pma_numbers") or []):
            if dt and (p not in pma_first or dt < pma_first[p]):
                pma_first[p] = dt
        for k in (r.get("k_numbers") or []):
            if dt and (k not in k_first or dt < k_first[k]):
                k_first[k] = dt

    orig_pmas_03 = [
        p for p in pmas
        if not (p.get("supplement_number") or "").strip() and (p.get("decision_date") or "") >= "2003-01-01"
    ]
    k_03 = [
        k for k in k510s
        if k.get("product_code") in ("LCJ", "OXF") and (k.get("decision_date") or "") >= "2003-01-01"
    ]

    def extract_te(recs, id_field, rmap):
        ts, evs = [], []
        for rec in recs:
            dd = parse_dt(rec.get("decision_date"))
            if not dd or dd < datetime(2003, 1, 1):
                continue
            rd = rmap.get(rec.get(id_field))
            if rd and rd >= dd:
                ts.append(max((rd - dd).days / 365.25, 0.01))
                evs.append(1)
            else:
                ts.append(max((cutoff - dd).days / 365.25, 0.01))
                evs.append(0)
        return np.array(ts, dtype=float), np.array(evs, dtype=int)

    tp, ep = extract_te(orig_pmas_03, "pma_number", pma_first)
    tk, ek = extract_te(k_03, "k_number", k_first)
    return tp, ep, tk, ek


def main(*, figure_1_only=False, pdf_names=None):
    save = partial(save_figure, pdf_names=pdf_names)
    master = json.loads(RES.read_text(encoding="utf-8"))
    m1 = master["module1_asr_and_landscape"]
    m2 = master["module2_risk_and_adjudication"]
    m3 = master["module3_regulatory_and_lag"]
    its = m1["its_models"]
    q_full = its["quarters_full"]
    q_post = its["quarters_post_asr"]

    # ==================================================================
    # Figure 1: Quarterly Reporting Trajectories & Reporting-Lag Audit
    # ==================================================================
    fig = plt.figure(figsize=(W, 162 * MM))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.22, 1.0], hspace=0.50, wspace=0.40,
        left=0.105, right=0.96, top=0.81, bottom=0.095,
    )

    # Panel A: Full 2010 Q1 - 2026 Q3 logarithmic quarterly series
    ax = fig.add_subplot(gs[0, :])
    series = [
        ("FTR_Silicone", "Silicone implants (FTR)", NAVY, "-"),
        ("FWM_Saline", "Saline implants (FWM)", VERM, "-"),
        ("LCJ_Expander", "Tissue expanders (LCJ)", TEAL, "--"),
        ("BIA_ALCL", "BIA-ALCL reports", PLUM, "-."),
        ("FTM_BreastMesh", "Breast mesh (FTM, control)", GOLD, ":"),
    ]
    x = np.arange(len(q_full))
    for key, lab, col, ls in series:
        y = np.array(its["quarterly_series"][key], dtype=float)
        # Zero is outside the log scale. Mark those quarters separately.
        ax.plot(x, np.where(y > 0, y, np.nan), color=col, ls=ls, lw=1.4, label=lab)
        zero_x = x[y == 0]
        if zero_x.size:
            ax.scatter(zero_x, np.full(zero_x.size, 0.51), marker="v", s=14,
                       facecolors="none", edgecolors=col, linewidths=0.9, zorder=4)
    i_asr = q_full.index("2019Q3")
    i_box = q_full.index("2021Q4")
    ax.axvline(i_asr, color=BLACK, lw=0.75, ls="--")
    ax.axvline(i_box, color=BLACK, lw=0.75, ls=":")
    ax.text(i_asr - 0.8, 30000, "2019 Q3: First post-ASR quarter\nand BIOCELL recall", ha="right", va="top", fontsize=6.6, color=BLACK)
    ax.text(i_box + 0.8, 30000, "2021 Q4: FDA\nboxed warning", ha="left", va="top", fontsize=6.6, color=BLACK)
    ax.text(
        0.015, 0.94,
        "2019 Q3 ITS step:\nSilicone +6,431/q (P < .001)\nBreast mesh +2.2/q (P = .28)",
        transform=ax.transAxes, fontsize=6.6, ha="left", va="top", color=BLACK,
    )
    ax.set_yscale("log")
    ax.set_yticks([1, 10, 100, 1000, 10000])
    use_plain_log(ax.yaxis)
    ax.set_ylim(0.37, 45000)
    ax.text(0.985, 0.035, "Open triangles indicate zero reports", transform=ax.transAxes,
            ha="right", va="center", fontsize=6.6, color=BLACK)
    ax.set_xlim(-0.8, len(q_full) - 0.2)
    ax.set_ylabel("Reports per quarter (log scale)")
    ax.set_title("Quarterly Breast-Device Reports Across Regulatory Regimes, 2010 Q1 to 2026 Q3", pad=36)
    ticks = [i for i, q in enumerate(q_full) if q.endswith("Q1") and int(q[:4]) % 2 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([q_full[i][:4] for i in ticks])
    ax.legend(
        frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.015),
        handlelength=2.0, columnspacing=1.2, fontsize=6.8,
    )
    clean(ax)
    tag(ax, "A", x=-0.09, y=1.24)

    # Panel B: Post-ASR steady state (2020 Q1 - 2026 Q3) with dual scale for BIA-ALCL legibility
    axb = fig.add_subplot(gs[1, 0])
    xp = np.arange(len(q_post))
    sil_p = its["quarterly_series"]["FTR_Silicone"][-len(q_post):]
    sal_p = its["quarterly_series"]["FWM_Saline"][-len(q_post):]
    alcl_p = its["quarterly_series"]["BIA_ALCL"][-len(q_post):]

    l1, = axb.plot(xp, sil_p, color=NAVY, lw=1.35, marker="o", ms=2.4, label="Silicone (left)")
    l2, = axb.plot(xp, sal_p, color=VERM, lw=1.35, marker="s", ms=2.4, label="Saline (left)")
    ib = q_post.index("2021Q4")
    axb.axvline(ib, color=BLACK, lw=0.75, ls=":")
    axb.text(ib + 0.4, 11450, "Boxed warning\n(2021 Q4)", fontsize=6.5, ha="left", va="top", color=BLACK)
    axb.set_ylim(0, 12000)
    axb.set_yticks([0, 3000, 6000, 9000, 12000])
    axb.yaxis.set_major_formatter(FuncFormatter(comma_int))
    axb.set_ylabel("Implant reports per quarter")
    axb.set_xlabel("Calendar quarter")
    axb.set_title("Post-ASR Quarterly Volume, 2020–2026", pad=8)
    show = [0, 4, 8, 12, 16, 20, 24]
    axb.set_xticks(show)
    axb.set_xticklabels([q_post[i][:4] for i in show])
    clean(axb)

    axb2 = axb.twinx()
    l3, = axb2.plot(xp, alcl_p, color=PLUM, lw=1.15, ls="-.", marker="D", ms=2.0, label="BIA-ALCL (right)")
    axb2.set_ylim(0, 600)
    axb2.set_yticks([0, 150, 300, 450, 600])
    axb2.set_ylabel("BIA-ALCL reports per quarter", color=PLUM)
    axb2.tick_params(axis="y", colors=PLUM, labelcolor=PLUM)
    axb2.spines["top"].set_visible(False)
    axb2.spines["left"].set_visible(False)
    axb2.spines["right"].set_visible(True)
    axb2.spines["right"].set_color(PLUM)
    axb2.grid(False)

    axb.legend(
        handles=[l1, l2, l3], frameon=False, loc="upper right",
        fontsize=6.5, handlelength=1.8, borderaxespad=0.2,
    )
    tag(axb, "B", x=-0.22, y=1.05)

    # Panel C: Event-to-receipt reporting lag by regulatory era
    axc = fig.add_subplot(gs[1, 1])
    lag = m1["reporting_lag_forensics"]
    eras = [
        ("pre_asr_2005_2016", "2005–16"),
        ("transition_2017_2018", "2017–18"),
        ("asr_sunset_2019", "2019"),
        ("post_asr_2020_2021", "2020–21"),
        ("post_boxed_2022_2026", "2022–26"),
    ]
    meds = [lag[k]["median_days"] for k, _ in eras]
    gt1y = [lag[k]["pct_gt_1yr"] for k, _ in eras]
    xpos = np.arange(len(eras))
    bar_cols = [VERM if k == "transition_2017_2018" else NAVY for k, _ in eras]
    axc.bar(xpos, meds, color=bar_cols, width=0.62)
    for i, (v, p1) in enumerate(zip(meds, gt1y)):
        axc.text(i, v + 4, f"{v:.0f} d\n({p1:.1f}%)", ha="center", va="bottom", fontsize=6.5, color=BLACK)
    axc.text(
        0.98, 0.96, "Labels: median lag\n(% >1 y); 2017–18 vs\n2005–16, P < .001",
        transform=axc.transAxes, ha="right", va="top", fontsize=6.5, color=BLACK,
    )
    axc.set_ylim(0, 215)
    axc.set_yticks([0, 50, 100, 150, 200])
    axc.set_ylabel("Median receipt minus event lag, d")
    axc.set_xlabel("Regulatory era")
    axc.set_xticks(xpos)
    axc.set_xticklabels([lab for _, lab in eras])
    axc.set_title("Event-to-Receipt Reporting Lag", pad=8)
    clean(axc)
    tag(axc, "C", x=-0.18, y=1.05)
    save(fig, "Figure_1")
    if figure_1_only:
        return

    # ==================================================================
    # Figure 2: Stacked 2-Panel Clinical Forest Plot With Numeric Table
    # ==================================================================
    d = m2["full_corpus_disproportionality"]
    enull = m2["empirical_null_calibration"]
    labels_ep = [
        ("bia_alcl", "BIA-ALCL"),
        ("seroma", "Seroma"),
        ("death", "Death"),
        ("rupture_deflation", "Rupture or deflation"),
        ("capsular_contracture", "Capsular contracture"),
        ("bia_scc", "BIA-SCC"),
    ]

    fig = plt.figure(figsize=(W, 152 * MM))
    gs = fig.add_gridspec(2, 1, hspace=0.40, left=0.17, right=0.58, top=0.90, bottom=0.07)

    panel_specs = [
        ("A", "Textured vs Smooth", d["textured_vs_smooth_all"], d["textured_vs_smooth_post2020"],
         enull["textured_vs_smooth_all"]["median_nc_or"], (0.35, 50.0), [0.5, 1, 2, 5, 10, 30]),
        ("B", "Silicone vs Saline", d["silicone_vs_saline_all"], d["silicone_vs_saline_post2020"],
         enull["silicone_vs_saline_all"]["median_nc_or"], (0.10, 10.0), [0.1, 0.25, 0.5, 1, 2, 5, 10]),
    ]

    for idx, (letter, title, b_all, b_post, null_med, xlims, xticks) in enumerate(panel_specs):
        ax = fig.add_subplot(gs[idx, 0])
        ypos = np.arange(len(labels_ep))[::-1]
        for shift, block, col, mk in ((0.16, b_all, NAVY, "o"), (-0.16, b_post, VERM, "s")):
            for y, (key, _) in zip(ypos, labels_ep):
                v = block[key]
                ax.plot([v["ci_low"], v["ci_high"]], [y + shift, y + shift], color=col, lw=1.25, solid_capstyle="butt")
                ax.plot(v["or"], y + shift, marker=mk, color=col, ms=4.3, linestyle="None")

        ax.axvline(1.0, color=BLACK, lw=0.75)
        ax.axvline(null_med, color=SLATE, lw=0.75, ls="--")
        ax.set_yticks(ypos)
        ax.set_yticklabels([lab for _, lab in labels_ep], fontsize=7.5)
        ax.set_xscale("log")
        ax.set_xlim(*xlims)
        ax.set_xticks(xticks)
        use_plain_log(ax.xaxis)
        ax.set_ylim(-0.65, len(labels_ep) - 0.35)
        ax.set_xlabel("Reporting odds ratio (95% CI, log scale)")
        ax.set_title(f"{title} (null median, {null_med:.2f})", loc="left", pad=12, fontsize=8.3)
        clean(ax)
        tag(ax, letter, x=-0.38, y=1.08)

        # Aligned right-hand clinical numeric table (axes fraction x > 1.03)
        x_c1, x_c2 = 1.05, 1.56
        ax.text(x_c1, 1.03, "All Years ROR (95% CI)", transform=ax.transAxes,
                fontsize=7.0, fontweight="bold", ha="left", va="bottom", color=NAVY, clip_on=False)
        ax.text(x_c2, 1.03, "2020–2026 ROR (95% CI)", transform=ax.transAxes,
                fontsize=7.0, fontweight="bold", ha="left", va="bottom", color=VERM, clip_on=False)

        for y, (key, _) in zip(ypos, labels_ep):
            va = b_all[key]
            vp = b_post[key]
            s_all = f"{va['or']:.2f} ({va['ci_low']:.2f}–{va['ci_high']:.2f})"
            s_post = f"{vp['or']:.2f} ({vp['ci_low']:.2f}–{vp['ci_high']:.2f})"
            # Convert data y to axes y fraction
            y_frac = (y - (-0.65)) / ((len(labels_ep) - 0.35) - (-0.65))
            ax.text(x_c1, y_frac, s_all, transform=ax.transAxes,
                    fontsize=7.0, ha="left", va="center", color=BLACK, clip_on=False)
            ax.text(x_c2, y_frac, s_post, transform=ax.transAxes,
                    fontsize=7.0, ha="left", va="center", color=BLACK, clip_on=False)

    handles = [
        Line2D([0], [0], color=NAVY, marker="o", ms=4.5, lw=1.25, label="All years (through Dec 9, 2026)"),
        Line2D([0], [0], color=VERM, marker="s", ms=4.5, lw=1.25, label="Post-ASR steady state (2020–2026)"),
        Line2D([0], [0], color=SLATE, ls="--", lw=0.85, label="Empirical-null negative-control median"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.52, 0.985), fontsize=7.0, columnspacing=1.2)
    save(fig, "Figure_2")

    # ==================================================================
    # Figure 3: Narrative Adjudication & Robotic Procedure Profile
    # ==================================================================
    fig = plt.figure(figsize=(W, 120 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.15], wspace=0.56,
                          left=0.13, right=0.98, top=0.78, bottom=0.15)

    # Panel A: Death narrative adjudication (n = 221)
    da = m2["dual_taxonomy_adjudication"]["arm_a_all_6code_deaths"]
    ax = fig.add_subplot(gs[0, 0])
    order_d = ["Device_Related", "Indeterminate", "Unrelated_Disease"]
    nice_d = ["Device-related", "Indeterminate", "Unrelated"]
    cols_d = [NAVY, GOLD, TEAL]
    vals_d = [da["consensus_pct"][k] for k in order_d]
    cnts_d = [da["consensus_counts"][k] for k in order_d]
    yd = np.arange(3)[::-1]
    ax.barh(yd, vals_d, color=cols_d, height=0.56)
    for y, v, n in zip(yd, vals_d, cnts_d):
        ax.text(v + 2.0, y, f"{v:.1f}%\n(n = {n})", va="center", ha="left", fontsize=6.6, color=BLACK)
    ax.set_yticks(yd)
    ax.set_yticklabels(nice_d, fontsize=7.2)
    ax.set_xlim(0, 86)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Share of 221 deaths, %")
    ax.set_title("Death Narratives (n = 221)\nDual-rule κ = 0.875; FDA κ = 0.542", fontsize=7.8, pad=22)
    ax.text(0.98, 0.06, "BIA-ALCL affirmed:\nn = 103", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.6, color=BLACK)
    clean(ax)
    tag(ax, "A", x=-0.36, y=1.18)

    # Panel B: Major harm (L3-L4) inside FDA-coded malfunction quotas (n = 80)
    ax = fig.add_subplot(gs[0, 1])
    mu = m2["dual_taxonomy_adjudication"]["arm_b_nonfatal_malfunction_200"]["malfunction_underclassification_audit"]["by_product_code"]
    codes_m = [("FTR", "Silicone\n(n = 40)"), ("FWM", "Saline\n(n = 10)"), ("LCJ", "Expander\n(n = 15)"), ("NAY", "Robotic\n(n = 15)")]
    ym = np.arange(len(codes_m))[::-1]
    pcts_m = [mu[c]["major_harm_L3_L4_pct"] for c, _ in codes_m]
    ns_m = [mu[c]["major_harm_L3_L4_n"] for c, _ in codes_m]
    lo_m = [mu[c]["major_harm_L3_L4_ci"][0] for c, _ in codes_m]
    hi_m = [mu[c]["major_harm_L3_L4_ci"][1] for c, _ in codes_m]
    ax.barh(ym, pcts_m, color=NAVY, height=0.56)
    for y, p, lo, hi, n_ev in zip(ym, pcts_m, lo_m, hi_m, ns_m):
        ax.plot([max(0.0, lo), hi], [y, y], color=BLACK, lw=0.85)
        if lo > 0:
            ax.plot([lo, lo], [y - 0.11, y + 0.11], color=BLACK, lw=0.85)
        ax.plot([hi, hi], [y - 0.11, y + 0.11], color=BLACK, lw=0.85)
        ax.text(hi + 3.0, y, f"{p:.1f}%", va="center", ha="left", fontsize=6.6, color=BLACK)
    ax.set_yticks(ym)
    ax.set_yticklabels([lab for _, lab in codes_m], fontsize=7.0)
    ax.set_xlim(0, 134)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Major harm (L3–L4), % (95% CI)")
    ax.set_title("Malfunction Quota (n = 80)\nStratified by Device Code", fontsize=7.8, pad=22)
    clean(ax)
    tag(ax, "B", x=-0.34, y=1.18)

    # Panel C: Robotic breast (n = 141) vs non-breast robotic sample (n = 300)
    ax = fig.add_subplot(gs[0, 2])
    prof = m2["robotic_mastectomy_nay_submodule"]["strict_profile"]
    nb = m2["robotic_mastectomy_nay_submodule"]["nonbreast_sample_profile"]
    items_r = [
        ("thermal", "Thermal"),
        ("infection", "Infection"),
        ("seroma", "Seroma"),
        ("necrosis", "Necrosis"),
        ("conv_open", "Open conv."),
    ]
    yr = np.arange(len(items_r))[::-1]
    bv = [prof[k]["pct"] for k, _ in items_r]
    blo = [prof[k]["ci_low"] for k, _ in items_r]
    bhi = [prof[k]["ci_high"] for k, _ in items_r]
    nv = [nb[k]["pct"] for k, _ in items_r]
    nlo = [nb[k]["ci_low"] for k, _ in items_r]
    nhi = [nb[k]["ci_high"] for k, _ in items_r]

    ax.barh(yr + 0.17, bv, height=0.31, color=NAVY, label="Breast (n = 141)")
    ax.barh(yr - 0.17, nv, height=0.31, color=GOLD, label="Other (n = 300)")
    for y, lo, hi, p in zip(yr, blo, bhi, bv):
        ax.plot([max(0.0, lo), hi], [y + 0.17, y + 0.17], color=BLACK, lw=0.75)
        ax.plot([hi, hi], [y + 0.10, y + 0.24], color=BLACK, lw=0.75)
        ax.text(hi + 1.2, y + 0.17, f"{p:.1f}%", va="center", ha="left", fontsize=6.4, color=BLACK)
    for y, lo, hi, p in zip(yr, nlo, nhi, nv):
        ax.plot([max(0.0, lo), hi], [y - 0.17, y - 0.17], color=BLACK, lw=0.75)
        ax.plot([hi, hi], [y - 0.24, y - 0.10], color=BLACK, lw=0.75)
        ax.text(hi + 1.2, y - 0.17, f"{p:.1f}%", va="center", ha="left", fontsize=6.4, color=SLATE)
    ax.set_yticks(yr)
    ax.set_yticklabels([lab for _, lab in items_r], fontsize=7.0)
    ax.set_xlim(0, 44)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Reports naming finding, %")
    ax.set_title("Robotic Narratives (NAY)\nBreast vs Non-Breast Sample", fontsize=7.8, pad=22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005),
              ncol=2, fontsize=6.3, columnspacing=0.8, handlelength=1.4)
    clean(ax)
    tag(ax, "C", x=-0.34, y=1.18)
    save(fig, "Figure_3")

    # ==================================================================
    # Figure 4: Authorization-Level Recall Incidence & Cross-Border Lags
    # ==================================================================
    tp, ep, tk, ek = load_primary_surv_details()
    surv = m3["post2003_recall_survival"]

    fig = plt.figure(figsize=(W, 128 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.40,
                          left=0.09, right=0.97, top=0.88, bottom=0.25)

    # Panel A: KM cumulative incidence from original authorization + aligned at-risk table
    ax = fig.add_subplot(gs[0, 0])
    for block, lab, col, ts_all, ev_all in (
        (surv["pma_original_ge2003"], "Original PMA (n = 7; 4 recalls)", NAVY, tp, ep),
        (surv["k510_lcj_oxf_ge2003"], "Expander/ADM 510(k) (n = 30; 6 recalls)", VERM, tk, ek),
    ):
        xs, ys = step_xy(block)
        ax.step(xs, ys, where="post", color=col, lw=1.55, label=lab)
        cens_t = ts_all[ev_all == 0]
        cens_t = cens_t[cens_t <= 16.0]
        cens_y = [ys[np.searchsorted(xs, ct, side="right") - 1] for ct in cens_t]
        ax.plot(cens_t, cens_y, linestyle="None", marker="|", ms=4.5, mew=0.85, color=col)

    ax.plot([10.0, 10.0], [0.0, 74.0], color=SLATE, lw=0.65, ls=":")
    ax.text(10.3, 6, "10-y CIF:\nPMA 50.0%\n510(k) 30.5%\nLog-rank P = .32",
            fontsize=6.7, ha="left", va="bottom", color=BLACK)
    ax.set_xlim(0, 16)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Years since original authorization")
    ax.set_ylabel("Cumulative first-recall incidence, %")
    ax.set_title("First Recall From Original Authorization (2003–2026)", fontsize=8.1, pad=8)
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)
    clean(ax)
    tag(ax, "A", x=-0.16, y=1.06)

    # Number-at-risk table cleanly aligned underneath Panel A x-axis
    grid_yrs = [0, 2, 4, 6, 8, 10, 12, 14, 16]
    pma_risk = [int(np.sum(tp >= g)) for g in grid_yrs]
    k510_risk = [int(np.sum(tk >= g)) for g in grid_yrs]
    ax.text(-0.18, -0.21, "No. at risk", transform=ax.transAxes, fontsize=6.7, fontweight="bold", ha="left", va="center", clip_on=False)
    ax.text(-0.18, -0.28, "PMA", transform=ax.transAxes, fontsize=6.7, ha="left", va="center", color=NAVY, clip_on=False)
    ax.text(-0.18, -0.35, "510(k)", transform=ax.transAxes, fontsize=6.7, ha="left", va="center", color=VERM, clip_on=False)
    for g, nr_p, nr_k in zip(grid_yrs, pma_risk, k510_risk):
        xf = g / 16.0
        ax.text(xf, -0.28, str(nr_p), transform=ax.transAxes, fontsize=6.7, ha="center", va="center", color=BLACK, clip_on=False)
        ax.text(xf, -0.35, str(nr_k), transform=ax.transAxes, fontsize=6.7, ha="center", va="center", color=BLACK, clip_on=False)

    # Panel B: Cross-border lags separating matched recalls (median |lag| = 55 d) from BIOCELL policy benchmarks
    ax = fig.add_subplot(gs[0, 1])
    bl = m3["tri_national_audit"]["biocell_timeline_lags_days"]
    pairs = m3["tri_national_audit"]["cross_border_matched_product_recall_lags"]["res_deduplicated_pairs"]
    pair_map = {}
    for p in pairs:
        t = p["hc_title"]
        if "Ideal" in t:
            pair_map["Ideal"] = p["fda_minus_hc_days"]
        elif "MENTOR" in t or "Mentor" in t:
            pair_map["Mentor"] = p["fda_minus_hc_days"]
        else:
            pair_map["BIOCELL"] = p["fda_minus_hc_days"]

    rows_b = [
        ("Ideal saline\n(US vs Canada)", pair_map["Ideal"], True),
        ("BIOCELL textured\n(US vs Canada)", pair_map["BIOCELL"], True),
        ("Mentor saline\n(US vs Canada)", pair_map["Mentor"], True),
        ("BIOCELL license\nsuspension (Canada)", bl["hc_suspension_to_us_fda"], False),
        ("BIOCELL statement\n(UK MHRA)", bl["uk_mhra_to_us_fda"], False),
    ]
    yb = np.array([4.3, 3.2, 2.1, 0.7, -0.4])
    ax.axvline(0, color=BLACK, lw=0.75)
    ax.axhline(1.42, color=SLATE, lw=0.65, ls="--")
    for y, (_, val, is_matched) in zip(yb, rows_b):
        if is_matched:
            col = NAVY if val >= 0 else VERM
            ax.barh(y, val, height=0.58, color=col, edgecolor=col, lw=0.8)
        else:
            ax.barh(y, val, height=0.58, facecolor="white", edgecolor=NAVY, lw=1.0, hatch="///")
        if val >= 0:
            ax.text(val + 7, y, f"+{val:.0f} d", va="center", ha="left", fontsize=6.8, color=BLACK)
        else:
            ax.text(val - 7, y, f"−{abs(val):.0f} d", va="center", ha="right", fontsize=6.8, color=BLACK)

    ax.text(0.98, 0.96, "Matched recalls (n = 3/12)\nMedian |lag| = 55 d\n9/12 (75.0%) unmatched",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=BLACK)
    ax.text(-228, 1.50, "Matched product recalls", fontsize=6.4, style="italic", color=SLATE, ha="left", va="bottom")
    ax.text(-228, 1.33, "Policy actions\n(excluded from median)", fontsize=6.4, style="italic", color=SLATE, ha="left", va="top")

    ax.set_yticks(yb)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=6.8)
    ax.set_ylim(-1.05, 5.05)
    ax.set_xlim(-235, 290)
    ax.set_xticks([-200, -100, 0, 100, 200])
    ax.set_xlabel("FDA date minus comparator date, d")
    ax.text(0.16, -0.25, "← FDA earlier", transform=ax.transAxes, fontsize=6.6, ha="center", color=VERM, clip_on=False)
    ax.text(0.76, -0.25, "FDA later →", transform=ax.transAxes, fontsize=6.6, ha="center", color=NAVY, clip_on=False)
    ax.set_title("Cross-Border Regulatory Action Lags", fontsize=8.1, pad=8)
    clean(ax)
    tag(ax, "B", x=-0.38, y=1.06)
    save(fig, "Figure_4")

    # ==================================================================
    # Supplementary Figure S3: Manufacturer Source Attribution & 2020-2026 Continuity
    # (Moved from main Figure 5 to maintain strict sequential main figure order
    #  and comply with JAMA Surgery's 5-display limit)
    # ==================================================================
    fig = plt.figure(figsize=(W, 118 * MM))
    gs = fig.add_gridspec(1, 2, wspace=0.32, left=0.09, right=0.98, top=0.79, bottom=0.15)

    # Panel A: Manufacturer share across all 4 device series (3 ASR cohorts vs 1 non-ASR control)
    ax = fig.add_subplot(gs[0, 0])
    era_keys = [
        ("pre_asr_2000_2016", "2000–16"),
        ("transition_2017_2018", "2017–18"),
        ("asr_sunset_2019", "2019"),
        ("post_asr_2020_2021", "2020–21"),
        ("post_boxed_2022_2026", "2022–26"),
    ]
    era = m1["era_forensics"]
    xe = np.arange(len(era_keys))
    specs_a = [
        ("FTR_Silicone", "Silicone implants (FTR)", NAVY, "o", "-"),
        ("FWM_Saline", "Saline implants (FWM)", VERM, "s", "-"),
        ("LCJ_Expander", "Tissue expanders (LCJ)", TEAL, "^", "--"),
        ("FTM_BreastMesh", "Breast mesh (FTM, non-ASR)", GOLD, "D", ":"),
    ]
    for key, lab, col, mk, ls in specs_a:
        vals = [era[ek][key]["mfr_pct"] for ek, _ in era_keys]
        ax.plot(xe, vals, color=col, marker=mk, ms=4.2, lw=1.4, ls=ls, label=lab)
    ax.set_ylim(15, 108)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylabel("Manufacturer-submitted reports, %")
    ax.set_xlabel("Regulatory era")
    ax.set_xticks(xe)
    ax.set_xticklabels([lab for _, lab in era_keys])
    ax.set_title("Reporter-Source Convergence After ASR Sunset", fontsize=8.2, pad=22)
    ax.legend(frameon=False, loc="lower right", fontsize=6.6, handlelength=2.0)
    clean(ax)
    tag(ax, "A", x=-0.16, y=1.15)

    # Panel B: Annual BIA-ALCL vs non-ASR Breast Mesh reports (2016-2026 YTD)
    ax = fig.add_subplot(gs[0, 1])
    years = list(range(2016, 2027))
    alcl = m1["cohorts"]["BIA_ALCL"]
    ftm = m1["cohorts"]["FTM_BreastMesh"]
    alcl_y = [alcl["year_2026_ytd" if y == 2026 else f"year_{y}"] for y in years]
    ftm_y = [ftm["year_2026_ytd" if y == 2026 else f"year_{y}"] for y in years]
    wb = 0.36
    ax.bar(np.array(years) - wb / 2, alcl_y, width=wb, color=PLUM, label="BIA-ALCL reports")
    ax.bar(np.array(years) + wb / 2, ftm_y, width=wb, color=GOLD, label="Breast mesh (FTM)")
    ax.axvline(2019.42, color=BLACK, lw=0.75, ls="--")
    for yr, val in zip(years, alcl_y):
        dx = 0.08 if yr == 2020 else 0.0
        ax.text(yr - wb / 2 + dx, val + 16, str(val), ha="center", va="bottom", fontsize=6.2, color=BLACK)
    ax.text(2026.35, 865, "2020–2026 BIA-ALCL:\n3,573 / 5,240 (68.2%)",
            ha="right", va="top", fontsize=6.7, color=BLACK)
    ax.set_ylim(0, 910)
    ax.set_yticks([0, 200, 400, 600, 800])
    ax.set_xlim(2015.3, 2026.7)
    ax.set_ylabel("Reports received per year")
    ax.set_xlabel("Calendar year (2026 YTD through Dec 9)")
    ax.set_title("Annual BIA-ALCL vs Breast Mesh Volume", fontsize=8.2, pad=22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005),
              ncol=2, fontsize=6.6, columnspacing=1.0, handlelength=1.5)
    ax.set_xticks(years)
    ax.set_xticklabels([f"'{str(y)[2:]}" for y in years])
    clean(ax)
    tag(ax, "B", x=-0.16, y=1.15)
    save(fig, "Figure_S3", to_submission=False)

    # ==================================================================
    # Supplementary Figure S1: Empirical-Null Negative-Control Calibration
    # ==================================================================
    fig = plt.figure(figsize=(W, 114 * MM))
    gs = fig.add_gridspec(1, 2, wspace=0.52, left=0.18, right=0.97, top=0.80, bottom=0.13)
    for i, (key, title, letter) in enumerate((
        ("textured_vs_smooth_all", "Textured vs Smooth Implants", "A"),
        ("silicone_vs_saline_all", "Silicone vs Saline Implants", "B"),
    )):
        ax = fig.add_subplot(gs[0, i])
        blk = m2["empirical_null_calibration"][key]
        controls = blk["controls"]
        logs = [c["log_or"] for c in controls]
        ors = [c["or"] for c in controls]
        names = [c["term"] for c in controls]
        y = np.arange(len(names))[::-1]
        ax.axvline(0.0, color=BLACK, lw=0.75)
        ax.axvline(blk["mu_null"], color=VERM, lw=0.85, ls="--")
        ax.plot(logs, y, linestyle="None", marker="o", color=NAVY, ms=4.5)
        for yi, lg, orv, nm in zip(y, logs, ors, names):
            # Place label left when negative OR immediately left of dashed empirical-null line
            if lg < 0.0 or (key == "silicone_vs_saline_all" and nm == "Anxiety"):
                ax.text(lg - 0.030, yi, f"{orv:.2f}", va="center", ha="right", fontsize=6.4, color=BLACK)
            else:
                ax.text(lg + 0.030, yi, f"{orv:.2f}", va="center", ha="left", fontsize=6.4, color=BLACK)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7.0)
        ax.set_xlim(min(logs) - 0.16, max(logs) + 0.18)
        ax.set_xlabel("Log reporting odds ratio (text: ROR)")
        ax.set_title(
            f"{title}\n(median ROR, {blk['median_nc_or']:.2f}; median log ROR, {blk['mu_null']:.2f}; MAD σ, {blk['sigma_null']:.2f})",
            fontsize=7.3, pad=8,
        )
        clean(ax)
        tag(ax, letter, x=-0.34, y=1.08)
    s1_handles = [
        Line2D([0], [0], color=NAVY, marker="o", ms=4.5, ls="None", label="Negative-control symptom"),
        Line2D([0], [0], color=BLACK, lw=0.8, label="Theoretical null (log ROR = 0)"),
        Line2D([0], [0], color=VERM, lw=0.85, ls="--", label="Empirical-null median (μ)"),
    ]
    fig.legend(handles=s1_handles, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.54, 0.975), fontsize=6.8, columnspacing=1.2)
    save(fig, "Figure_S1", to_submission=False)

    # ==================================================================
    # Supplementary Figure S2: Recall Unit Sensitivity & Recall Classes
    # ==================================================================
    fig = plt.figure(figsize=(W, 106 * MM))
    gs = fig.add_gridspec(1, 2, wspace=0.34, left=0.09, right=0.98, top=0.84, bottom=0.16)
    ax = fig.add_subplot(gs[0, 0])
    for block, lab, col, ls in (
        (surv["pma_original_ge2003"], "Original PMA (n = 7, primary; P = .32)", NAVY, "-"),
        (surv["k510_lcj_oxf_ge2003"], "Expander/ADM 510(k) (n = 30, primary)", VERM, "-"),
        (surv["pma_all_actions_ge2003"], "All PMA actions (n = 391, sensitivity; P = .042)", SLATE, "--"),
    ):
        xs, ys = step_xy(block)
        ax.step(xs, ys, where="post", color=col, lw=1.4, ls=ls, label=lab)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 88)
    ax.set_xlabel("Years since regulatory decision")
    ax.set_ylabel("Cumulative first-recall incidence, %")
    ax.set_title("Recall Unit Sensitivity: Original vs Action-Level", fontsize=8.0, pad=8)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)
    clean(ax)
    tag(ax, "A", x=-0.15, y=1.06)

    ax = fig.add_subplot(gs[0, 1])
    cls = m3["fda_recalls_summary"]["by_fda_class_records"]
    order_c = ["Class I", "Class II", "Class III", "Pre-2012/Unclassified"]
    short_c = ["Class I", "Class II", "Class III", "Pre-2012/\nUnclassified"]
    vals_c = [cls.get(k, 0) for k in order_c]
    tot_c = sum(vals_c)
    ax.bar(np.arange(len(order_c)), vals_c, color=[VERM, NAVY, TEAL, GOLD], width=0.58)
    for i, v in enumerate(vals_c):
        ax.text(i, v + 0.5, f"{v}\n({v / tot_c * 100:.1f}%)", ha="center", va="bottom", fontsize=6.7, color=BLACK)
    ax.set_xticks(np.arange(len(order_c)))
    ax.set_xticklabels(short_c, fontsize=7.0)
    ax.set_ylabel("Core FDA recall records (n = 44)")
    ax.set_ylim(0, max(vals_c) + 6)
    ax.text(0.97, 0.94, "27 / 44 (61.4%) open\nTerminated median: 211 d",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.6, color=BLACK)
    ax.set_title("US FDA Core Breast-Device Recall Severity", fontsize=8.0, pad=8)
    clean(ax)
    tag(ax, "B", x=-0.16, y=1.06)
    save(fig, "Figure_S2", to_submission=False)
    print("Refreshed 300-DPI previews. PDFs written:", "all 7" if pdf_names is None else sorted(pdf_names))


if __name__ == "__main__":
    main()
