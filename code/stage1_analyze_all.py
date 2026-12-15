#!/usr/bin/env python3
"""
Stage 1B Complete Quantitative, Forensic, Adjudication & Tri-National Regulatory Modeling
Study: Post-Market Failure Architecture, ASR Disentanglement, Dual-Taxonomy
Computational Narrative Adjudication, and Tri-National Recall Lag Across Breast
Reconstruction Devices (2000–2026).

Produces frozen ground truth:
  - _WORK/03_results/master_results.json
  - _WORK/03_results/adjudication_breast_devices.csv  (ALL 221 6-code deaths + 200 stratified non-fatal/malfunction = 421 cases)
  - _WORK/03_results/tri_national_recall_lag.csv
  - _WORK/05_tables/table1_cohort_asr.csv
  - _WORK/05_tables/table2_risk_architecture.csv
  - _WORK/05_tables/table3_regulatory_lag.csv
"""
import csv
import gzip
import html
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK" / "01_raw_data"
PRIM_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
RES_DIR = BASE_DIR / "_WORK" / "03_results"
TAB_DIR = BASE_DIR / "_WORK" / "05_tables"
RES_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# STATISTICAL HELPERS
# ==============================================================================
def load_gz(p: Path):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def parse_dt(s):
    if not s:
        return None
    s = str(s).strip().replace("-", "")
    if len(s) >= 8 and s[:8].isdigit():
        try:
            dt = datetime.strptime(s[:8], "%Y%m%d")
            if 1970 <= dt.year <= 2027:
                return dt
        except ValueError:
            return None
    return None


def exact_or_ci(a: int, b: int, c: int, d: int):
    """2x2 OR (Haldane-Anscombe +0.5 only if any zero cell), Woolf 95% CI, chi2/Fisher P,
    IC025 (Bayesian shrinkage), and VanderWeele E-value (strictly conservative sqrt(OR) when prev >=15%)."""
    n1 = a + b
    n0 = c + d
    prev1 = a / n1 if n1 > 0 else 0.0
    prev0 = c / n0 if n0 > 0 else 0.0
    overall_prev = (a + c) / (n1 + n0) if (n1 + n0) > 0 else 0.0
    if min(a, b, c, d) == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        used_haldane = True
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        used_haldane = False
    or_val = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(or_val) - 1.959964 * se)
    hi = math.exp(math.log(or_val) + 1.959964 * se)
    # Fisher for small counts, chi-square log-survival P for large counts.
    # 1 - cdf cancels to 0 once the statistic is large; logsf does not.
    if min(a, b, c, d) < 20 or (n1 + n0) < 2000:
        _, p_fisher = stats.fisher_exact([[a, b], [c, d]])
        if p_fisher and p_fisher > 0:
            p_pack = {"p_value": float(p_fisher), "p_log10": round(math.log10(float(p_fisher)), 2)}
        else:
            chi2 = float(stats.chi2_contingency([[a, b], [c, d]], correction=False)[0])
            p_pack = chi2_p_1df(chi2)
    else:
        chi2 = float(stats.chi2_contingency([[a, b], [c, d]], correction=False)[0])
        p_pack = chi2_p_1df(chi2)
    pval = p_pack["p_value"]
    # Bayesian IC025 (Bate/Norén gamma-Poisson approximation)
    N = n1 + n0
    exp_a = n1 * (a + c) / N if N > 0 else 0.0
    ic = math.log2((a + 0.5) / (exp_a + 0.5)) if exp_a >= 0 else 0.0
    ic_sd = (1.0 / math.log(2)) * math.sqrt(1.0 / (a + 0.5) + 1.0 / (exp_a + 0.5))
    ic025 = ic - 1.959964 * ic_sd
    # VanderWeele E-value (common outcome >=15% uses conservative sqrt(OR) transform!)
    common_outcome = (overall_prev >= 0.15) or (prev1 >= 0.15) or (prev0 >= 0.15)
    ev_pt, ev_ci = compute_evalue(or_val, lo, hi, common=common_outcome)
    return {
        "a": int(a), "n1": int(n1), "pct1": round(prev1 * 100, 2),
        "c": int(c), "n0": int(n0), "pct0": round(prev0 * 100, 2),
        "or": round(or_val, 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2),
        "log_or": round(math.log(or_val), 4), "se_log_or": round(se, 4),
        "p_value": pval, "p_log10": p_pack["p_log10"], "ic025": round(ic025, 2),
        "common_outcome_sqrt_rule": bool(common_outcome),
        "e_value_point": round(ev_pt, 2), "e_value_ci": round(ev_ci, 2),
        "haldane_correction": used_haldane,
    }


def compute_evalue(est: float, ci_lo: float, ci_hi: float, common: bool = False):
    """VanderWeele & Ding (2017): For OR with outcome prevalence >=15%, transform OR -> sqrt(OR)."""
    def _ev(rr):
        if rr <= 1.0:
            return 1.0
        return rr + math.sqrt(rr * (rr - 1.0))

    if est >= 1.0:
        rr_pt = math.sqrt(est) if common else est
        rr_ci = (math.sqrt(ci_lo) if common else ci_lo) if ci_lo > 1.0 else 1.0
    else:
        inv_pt = 1.0 / est if est > 0 else 1.0
        inv_ci = (1.0 / ci_hi) if (ci_hi < 1.0 and ci_hi > 0) else 1.0
        rr_pt = math.sqrt(inv_pt) if common else inv_pt
        rr_ci = math.sqrt(inv_ci) if (common and inv_ci > 1.0) else inv_ci
    return _ev(rr_pt), _ev(rr_ci)


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (round(p * 100, 2), round(lo * 100, 2), round(hi * 100, 2))


def p_from_log(log_p: float):
    """Two-sided tail probability from a natural-log P, without 1-cdf cancellation."""
    if log_p is None or not math.isfinite(log_p):
        return {"p_value": None, "p_log10": None}
    log10_p = float(log_p / math.log(10.0))
    if log_p < -700.0:
        p_val = None
    else:
        p_val = float(math.exp(log_p))
        if p_val == 0.0:
            p_val = None
    return {"p_value": p_val, "p_log10": round(log10_p, 2)}


def two_sided_norm_p(z: float):
    az = abs(float(z))
    if not math.isfinite(az):
        return {"p_value": None, "p_log10": None}
    if az == 0.0:
        return {"p_value": 1.0, "p_log10": 0.0}
    return p_from_log(math.log(2.0) + float(stats.norm.logsf(az)))


def chi2_p_1df(chi2: float):
    """df=1 chi-square tail equals a two-sided normal tail of sqrt(chi2).

    scipy.stats.chi2.logsf returns -inf once the statistic is only a few thousand,
    which is routine for these report counts. The normal tail stays finite in log space.
    """
    if not math.isfinite(chi2) or chi2 < 0:
        return {"p_value": None, "p_log10": None}
    return two_sided_norm_p(math.sqrt(chi2))


_NEG_BEFORE = re.compile(
    r"(?:ruled\s+out|excluded|negative\s+for|no\s+evidence\s+of|no\s+signs?\s+of|"
    r"not\s+consistent\s+with|without\s+evidence\s+of|did\s+not\s+(?:have|show|demonstrate)|"
    r"not\s+diagnostic\s+of|not\s+identified)\W{0,48}?"
    r"(?:bia[-\s]?)?(?:alcl|anaplastic large cell(?: lymphoma)?|squamous cell carcinoma|scc)\b",
    re.I,
)
_NEG_AFTER = re.compile(
    r"\b(?:bia[-\s]?)?(?:alcl|anaplastic large cell(?: lymphoma)?|squamous cell carcinoma)\b"
    r"\W{0,40}?(?:was\s+|were\s+)?(?:ruled\s+out|excluded|negative|not\s+confirmed|not\s+identified|not\s+present)",
    re.I,
)


def strip_negated_malignancy(blob: str) -> str:
    """Drop lymphoma or carcinoma mentions that the narrative explicitly negates."""
    blob = _NEG_BEFORE.sub(" ", blob or "")
    blob = _NEG_AFTER.sub(" ", blob)
    return blob


def cohen_kappa_weighted(y1, y2, weights="unweighted", n_boot=1000, seed=42):
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)
    cats = sorted(set(y1.tolist()) | set(y2.tolist()))
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    a = np.array([idx[v] for v in y1])
    b = np.array([idx[v] for v in y2])

    def _calc(aa, bb):
        n = len(aa)
        O = np.zeros((k, k), dtype=float)
        for i, j in zip(aa, bb):
            O[i, j] += 1.0
        O /= n
        E = np.outer(O.sum(axis=1), O.sum(axis=0))
        W = np.zeros((k, k), dtype=float)
        for i in range(k):
            for j in range(k):
                if weights == "quadratic":
                    W[i, j] = ((i - j) / max(k - 1, 1)) ** 2
                else:
                    W[i, j] = 0.0 if i == j else 1.0
        denom = float((W * E).sum())
        if denom <= 1e-12:
            return 1.0
        return 1.0 - float((W * O).sum()) / denom

    pt = _calc(a, b)
    rng = np.random.default_rng(seed)
    boots = []
    n = len(a)
    for _ in range(n_boot):
        ii = rng.integers(0, n, size=n)
        boots.append(_calc(a[ii], b[ii]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    raw_agree = float((a == b).mean() * 100.0)
    return {"kappa": round(pt, 3), "ci_low": round(float(lo), 3), "ci_high": round(float(hi), 3), "raw_agreement_pct": round(raw_agree, 1)}


def fit_its_newey_west(quarters: list, counts: list, break1_q: str = None, break2_q: str = None, maxlags: int = 3):
    """Segmented ITS OLS with Newey-West HAC standard errors on quarterly counts."""
    y = np.asarray(counts, dtype=float)
    n = len(y)
    t = np.arange(n, dtype=float)
    X_dict = {"const": np.ones(n), "time": t}
    if break1_q and break1_q in quarters:
        b1 = quarters.index(break1_q)
        X_dict["step1"] = (t >= b1).astype(float)
        X_dict["slope1"] = np.maximum(0.0, t - b1)
    if break2_q and break2_q in quarters:
        b2 = quarters.index(break2_q)
        X_dict["step2"] = (t >= b2).astype(float)
        X_dict["slope2"] = np.maximum(0.0, t - b2)
    X = pd.DataFrame(X_dict)
    mod = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    res = {"n_quarters": n, "r2": round(float(mod.rsquared), 3), "terms": {}}
    for col in X.columns:
        ci = mod.conf_int().loc[col]
        se_c = float(mod.bse[col])
        pack = two_sided_norm_p(float(mod.params[col]) / se_c) if se_c > 0 else {"p_value": None, "p_log10": None}
        res["terms"][col] = {
            "coef": round(float(mod.params[col]), 2),
            "se": round(se_c, 2),
            "ci_low": round(float(ci[0]), 2),
            "ci_high": round(float(ci[1]), 2),
            "p_value": pack["p_value"],
            "p_log10": pack["p_log10"],
        }
    return res


def full_text_of(rec: dict) -> str:
    parts = [t[1] for t in (rec.get("texts") or []) if len(t) >= 2 and t[1]]
    return " ".join(parts)


def primary_code_of(rec: dict) -> str:
    for d in rec.get("devices") or []:
        c = d.get("code")
        if c:
            return str(c).upper()
    return "UNK"


def primary_brand_of(rec: dict) -> str:
    for d in rec.get("devices") or []:
        b = d.get("brand") or d.get("generic")
        if b:
            return str(b)
    return "Unknown"


def primary_mfr_of(rec: dict) -> str:
    for d in rec.get("devices") or []:
        m = d.get("mfr")
        if m:
            return str(m).upper()
    return "UNKNOWN"


def normalize_mfr(m: str) -> str:
    u = (m or "").upper()
    if any(k in u for k in ("ALLERGAN", "INAMED", "MCGHAN", "NATRELLE", "ABBVIE")):
        return "Allergan/AbbVie"
    if any(k in u for k in ("MENTOR", "JOHNSON")):
        return "Mentor/J&J"
    if "SIENTRA" in u:
        return "Sientra"
    if "IDEAL" in u:
        return "Ideal Implant"
    if "ESTABLISHMENT" in u or "MOTIVA" in u:
        return "Establishment Labs/Motiva"
    if "INTUITIVE" in u:
        return "Intuitive Surgical"
    if "LIFECELL" in u or "ALLODERM" in u:
        return "LifeCell/AlloDerm"
    if "GORE" in u:
        return "W.L. Gore"
    if "BRAUN" in u:
        return "B. Braun"
    return "Other/Unknown"


def extract_implant_duration_years(rec: dict):
    """Extract implant-to-event duration in years (>0 and <=40y) from:
    (1) Structured FDA device_age_text ('20 YR', '8 MO', etc.),
    (2) Narrative explicit duration ('implanted for 8 years', '7 years post-implantation'),
    (3) Narrative implant year ('implanted in 2011', 'done in 2007', 'put in 1998'), or
    (4) device_date_of_manufacture -> date_of_event proxy."""
    # 1. Structured FDA device_age_text
    for dv in rec.get("devices") or []:
        at = (dv.get("age_text") or "").strip()
        if at:
            ma = re.match(r"^(\d+(?:\.\d+)?)\s*(YR|YRS|YEAR|YEARS|MO|MOS|MONTH|MONTHS|WK|WKS|WEEK|WEEKS|DA|DAY|DAYS)\b", at, re.I)
            if ma:
                val = float(ma.group(1))
                u = ma.group(2).upper()
                yrs = val if u.startswith("Y") else (val / 12.0 if u.startswith("M") else (val / 52.18 if u.startswith("W") else val / 365.25))
                if 0.02 <= yrs <= 40.0:
                    return round(yrs, 2), "fda_device_age"
    txt = full_text_of(rec)
    dt_ev = parse_dt(rec.get("date_of_event")) or parse_dt(rec.get("date_received"))
    # 2. Explicit narrative duration
    m = re.search(r"(?:implanted|implantation|in\s+place|post[- ]?implant(?:ation)?|breast\s+implant[s]?\s+(?:for|of)|had\s+(?:her|their|the)?\s*implants?\s+for)\s+(?:approximately\s+|about\s+|over\s+)?(\d{1,2}(?:\.\d+)?)\s*(years?|yrs?|months?|mos?)\b", txt, re.I)
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        yrs = val / 12.0 if unit.startswith("m") else val
        if 0.02 <= yrs <= 40.0:
            return round(yrs, 2), "narrative_duration"
    # 3. Explicit narrative implant year
    m2 = re.search(r"(?:implanted|placed|inserted|put\s+in|implant(?:s)?\s+done|augmentation\s+in|reconstruction\s+in)\s+(?:on|in|approximately)?\s*(?:\d{1,2}[-/][A-Za-z0-9]{2,3}[-/])?(19[89]\d|20[0-2]\d)\b", txt, re.I)
    if not m2:
        m2 = re.search(r"\bin\s+(19[89]\d|20[0-2]\d)\b.{0,40}?(?:breast\s+implant|silicone|saline|augmentation|expander)", txt, re.I)
    if m2 and dt_ev:
        imp_yr = int(m2.group(1))
        yrs = dt_ev.year + (dt_ev.month - 6.5) / 12.0 - imp_yr
        if 0.05 <= yrs <= 40.0:
            return round(yrs, 2), "narrative_year"
    # 4. Manufacture date -> event date proxy
    if dt_ev:
        for dv in rec.get("devices") or []:
            dm = parse_dt(dv.get("date_mfr"))
            if dm and dt_ev > dm:
                yrs = (dt_ev - dm).days / 365.25
                if 0.05 <= yrs <= 40.0:
                    return round(yrs, 2), "mfg_to_event"
    return None, None


# ==============================================================================
# MODULE 1: ASR FORENSIC DISENTANGLEMENT & MULTI-DEVICE LANDSCAPE
# ==============================================================================
def run_module1(agg: dict, case_pools: dict):
    print("[Module 1] Running ASR Historical-Dump Disentanglement & Multi-Device Landscape...", flush=True)
    cohorts_out = {}
    core_6 = ["FTR_Silicone", "FWM_Saline", "LCJ_Expander", "OXF_ADM", "FTM_BreastMesh", "NAY_RoboticBreast"]
    total_6 = sum(agg["cohorts"][c]["total"] for c in core_6)

    for c in core_6 + ["BIA_ALCL", "BIA_SCC", "Textured_All", "Smooth_All", "Textured_FTR", "Smooth_FTR", "Textured_FWM", "Smooth_FWM", "NAY_All"]:
        d = agg["cohorts"][c]
        tot = int(d["total"])
        ev = {x["term"]: int(x["count"]) for x in d.get("event_type", [])}
        src = {x["term"]: int(x["count"]) for x in d.get("report_source", [])}
        post = d.get("post_asr_2020_2026") or {}
        dr = d.get("date_received_series") or {}
        yr_map = dr.get("yearly") or {}
        series_present = bool(yr_map)
        # A missing window query is not a zero. Use the yearly series when that series was actually retrieved.
        if "total" in post:
            post_tot = int(post.get("total") or 0)
            post_source = "dedicated_window_query"
            post_ev = {x["term"]: int(x["count"]) for x in (post.get("event_type") or [])}
        elif series_present:
            post_tot = int(sum(int(yr_map.get(str(y), 0)) for y in range(2020, 2027)))
            post_source = "sum_of_yearly_date_received_2020_2026"
            post_ev = {}
        else:
            post_tot = None
            post_source = "not_queried"
            post_ev = {}
        def _yr(y):
            return int(yr_map.get(str(y), 0)) if series_present else None
        cohorts_out[c] = {
            "total": tot,
            "deaths": ev.get("Death", 0),
            "injuries": ev.get("Injury", 0),
            "malfunctions": ev.get("Malfunction", 0),
            "other_unclassified": max(0, tot - ev.get("Death", 0) - ev.get("Injury", 0) - ev.get("Malfunction", 0)),
            "death_pct": round(ev.get("Death", 0) / tot * 100, 3) if tot else 0.0,
            "injury_pct": round(ev.get("Injury", 0) / tot * 100, 2) if tot else 0.0,
            "malfunction_pct": round(ev.get("Malfunction", 0) / tot * 100, 2) if tot else 0.0,
            "mfr_report_pct": round(src.get("Manufacturer report", 0) / tot * 100, 1) if tot else 0.0,
            "voluntary_report_pct": round(src.get("Voluntary report", 0) / tot * 100, 1) if tot else 0.0,
            "user_facility_pct": round(src.get("User Facility report", 0) / tot * 100, 1) if tot else 0.0,
            "post_2020_2026_total": post_tot,
            "post_2020_2026_source": post_source,
            "post_2020_2026_share_pct": round(post_tot / tot * 100, 1) if (tot and post_tot is not None) else None,
            "post_2020_2026_deaths": post_ev.get("Death", 0) if post_source == "dedicated_window_query" else None,
            "post_2020_2026_injuries": post_ev.get("Injury", 0) if post_source == "dedicated_window_query" else None,
            "post_2020_2026_malfunctions": post_ev.get("Malfunction", 0) if post_source == "dedicated_window_query" else None,
            "year_2016": _yr(2016),
            "year_2017": _yr(2017),
            "year_2018": _yr(2018),
            "year_2019": _yr(2019),
            "year_2020": _yr(2020),
            "year_2021": _yr(2021),
            "year_2022": _yr(2022),
            "year_2023": _yr(2023),
            "year_2024": _yr(2024),
            "year_2025": _yr(2025),
            "year_2026_ytd": _yr(2026),
            "composite_endpoints_all": d.get("composite_endpoints_all", {}),
            "composite_endpoints_post_2020_2026": d.get("composite_endpoints_post_2020_2026", {}),
        }

    # ASR fold-change discontinuities (2016 baseline vs 2019 ASR sunset vs 2020-2025 post-ASR mean/yr)
    asr_fold = {}
    for c in ["FTR_Silicone", "FWM_Saline", "LCJ_Expander", "OXF_ADM", "FTM_BreastMesh", "NAY_RoboticBreast", "BIA_ALCL", "Textured_All", "Smooth_All"]:
        yr_map = agg["cohorts"][c].get("date_received_series", {}).get("yearly", {})
        pre_mean = np.mean([yr_map.get(str(y), 0) for y in range(2010, 2017)])
        y16 = yr_map.get("2016", 0)
        y19 = yr_map.get("2019", 0)
        post_mean = np.mean([yr_map.get(str(y), 0) for y in range(2020, 2026)])
        asr_fold[c] = {
            "mean_2010_2016": round(float(pre_mean), 1),
            "y2016": int(y16),
            "y2019_sunset": int(y19),
            "mean_2020_2025_steady": round(float(post_mean), 1),
            "fold_2019_vs_2010_2016": round(y19 / pre_mean, 1) if pre_mean > 0 else None,
            "fold_post_vs_2010_2016": round(float(post_mean / pre_mean), 1) if pre_mean > 0 else None,
            "y2020": int(yr_map.get("2020", 0)),
            "y2025": int(yr_map.get("2025", 0)),
            "post_2020_to_2025_pct_change": round((yr_map.get("2025", 0) - yr_map.get("2020", 0)) / max(yr_map.get("2020", 0), 1) * 100, 1) if yr_map.get("2020", 0) > 0 else None,
        }

    # Reporting-Lag Forensics (date_received - date_of_event across eras on deduplicated implant multi-era sample)
    lag_by_era = {}
    all_impl_cases = list({r["mdr_report_key"]: r for r in (case_pools["ftr"] + case_pools["fwm"])}.values())
    era_bins = [
        ("pre_asr_2005_2016", 2005, 2016),
        ("transition_2017_2018", 2017, 2018),
        ("asr_sunset_2019", 2019, 2019),
        ("post_asr_2020_2021", 2020, 2021),
        ("post_boxed_2022_2026", 2022, 2026),
    ]
    for elbl, y0, y1 in era_bins:
        lags = []
        missing_ev = 0
        n_tot = 0
        for r in all_impl_cases:
            dr = parse_dt(r.get("date_received"))
            if not dr or not (y0 <= dr.year <= y1):
                continue
            n_tot += 1
            de = parse_dt(r.get("date_of_event"))
            if not de:
                missing_ev += 1
                continue
            diff = (dr - de).days
            if 0 <= diff <= 365 * 40:
                lags.append(diff)
        arr = np.array(lags, dtype=float)
        lag_by_era[elbl] = {
            "n_total": n_tot,
            "n_valid_lag": len(lags),
            "missing_event_date_pct": round(missing_ev / n_tot * 100, 1) if n_tot else 0.0,
            "median_days": round(float(np.median(arr)), 1) if len(arr) else None,
            "iqr_low_days": round(float(np.percentile(arr, 25)), 1) if len(arr) else None,
            "iqr_high_days": round(float(np.percentile(arr, 75)), 1) if len(arr) else None,
            "pct_gt_1yr": round(float((arr > 365).mean() * 100), 1) if len(arr) else None,
            "pct_gt_3yr": round(float((arr > 1095).mean() * 100), 1) if len(arr) else None,
        }
    # Mann-Whitney tests: 2017-2018 ASR-transition backlog lag vs pre-ASR (2005-2016) & vs post-2022 steady-state
    lags_pre = [(parse_dt(r["date_received"]) - parse_dt(r["date_of_event"])).days for r in all_impl_cases if parse_dt(r.get("date_received")) and parse_dt(r.get("date_of_event")) and 2005 <= parse_dt(r["date_received"]).year <= 2016 and 0 <= (parse_dt(r["date_received"]) - parse_dt(r["date_of_event"])).days <= 14600]
    lags_1718 = [(parse_dt(r["date_received"]) - parse_dt(r["date_of_event"])).days for r in all_impl_cases if parse_dt(r.get("date_received")) and parse_dt(r.get("date_of_event")) and parse_dt(r["date_received"]).year in (2017, 2018) and 0 <= (parse_dt(r["date_received"]) - parse_dt(r["date_of_event"])).days <= 14600]
    lags_19 = [(parse_dt(r["date_received"]) - parse_dt(r["date_of_event"])).days for r in all_impl_cases if parse_dt(r.get("date_received")) and parse_dt(r.get("date_of_event")) and parse_dt(r["date_received"]).year == 2019 and 0 <= (parse_dt(r["date_received"]) - parse_dt(r["date_of_event"])).days <= 14600]
    lags_post = [(parse_dt(r["date_received"]) - parse_dt(r["date_of_event"])).days for r in all_impl_cases if parse_dt(r.get("date_received")) and parse_dt(r.get("date_of_event")) and parse_dt(r["date_received"]).year >= 2022 and 0 <= (parse_dt(r["date_received"]) - parse_dt(r["date_of_event"])).days <= 14600]
    mw_lag_1718_vs_pre_p = float(stats.mannwhitneyu(lags_1718, lags_pre, alternative="two-sided").pvalue) if (lags_1718 and lags_pre) else 1.0
    mw_lag_1718_vs_post_p = float(stats.mannwhitneyu(lags_1718, lags_post, alternative="two-sided").pvalue) if (lags_1718 and lags_post) else 1.0
    mw_lag_p = float(stats.mannwhitneyu(lags_19, lags_post, alternative="two-sided").pvalue) if (lags_19 and lags_post) else 1.0

    # Quarterly ITS Regression:
    # (A) Full 2010Q1-2026Q3 (67 complete quarters; exclude incomplete 2026Q4!) with break1=2019Q3 (ASR sunset + BIOCELL recall) & break2=2021Q4 (Boxed Warning)
    # (B) Pure Post-ASR Steady-State 2020Q1-2026Q3 (27 complete quarters) isolating ONLY break=2021Q4 (Oct 2021 Boxed Warning) completely free of ASR!
    q_full = [f"{yr}Q{q}" for yr in range(2010, 2027) for q in range(1, 5) if not (yr == 2026 and q == 4)]
    q_post = [q for q in q_full if q >= "2020Q1"]
    its_results = {"quarters_full": q_full, "quarters_post_asr": q_post, "full_2010_2026Q3": {}, "post_asr_2020_2026Q3": {}, "quarterly_series": {}}
    for c in ["FTR_Silicone", "FWM_Saline", "LCJ_Expander", "FTM_BreastMesh", "NAY_RoboticBreast", "BIA_ALCL", "Textured_All", "Smooth_All"]:
        qmap = agg["cohorts"][c].get("date_received_series", {}).get("quarterly_2010_2026", {})
        s_full = [int(qmap.get(q, 0)) for q in q_full]
        s_post = [int(qmap.get(q, 0)) for q in q_post]
        its_results["quarterly_series"][c] = s_full
        its_results["full_2010_2026Q3"][c] = fit_its_newey_west(q_full, s_full, break1_q="2019Q3", break2_q="2021Q4")
        its_results["post_asr_2020_2026Q3"][c] = fit_its_newey_west(q_post, s_post, break1_q="2021Q4", break2_q=None)

    # Era-stratified event_type & manufacturer share forensics
    era_forensics = {}
    for ename, cdict in agg.get("asr_era_forensics", {}).items():
        era_forensics[ename] = {}
        for c, v in cdict.items():
            tot = int(v["total"])
            ev = {x["term"]: int(x["count"]) for x in v.get("event_type", [])}
            src = {x["term"]: int(x["count"]) for x in v.get("report_source", [])}
            era_forensics[ename][c] = {
                "total": tot,
                "death_pct": round(ev.get("Death", 0) / tot * 100, 3) if tot else 0.0,
                "injury_pct": round(ev.get("Injury", 0) / tot * 100, 1) if tot else 0.0,
                "malfunction_pct": round(ev.get("Malfunction", 0) / tot * 100, 1) if tot else 0.0,
                "mfr_pct": round(src.get("Manufacturer report", 0) / tot * 100, 1) if tot else 0.0,
            }

    smooth_excess = int(agg["cohorts"]["Smooth_FTR"]["total"] + agg["cohorts"]["Smooth_FWM"]["total"] - agg["cohorts"]["Smooth_All"]["total"])
    textured_excess = int(agg["cohorts"]["Textured_FTR"]["total"] + agg["cohorts"]["Textured_FWM"]["total"] - agg["cohorts"]["Textured_All"]["total"])
    return {
        "openfda_last_updated": agg["openfda_last_updated"],
        "total_6codes_mdrs": total_6,
        "denominator_architecture": {
            "code_membership_sum_6": total_6,
            "unique_patients": None,
            "interpretation": "Sum of six code-specific report searches. A report that lists more than one product code is counted once in each search. This is not a count of unique reports or unique patients.",
            "smooth_ftr_plus_fwm_minus_combined": smooth_excess,
            "textured_ftr_plus_fwm_minus_combined": textured_excess,
        },
        "cohorts": cohorts_out,
        "asr_fold_changes": asr_fold,
        "reporting_lag_forensics": lag_by_era,
        "reporting_lag_2017_2018_vs_pre_p": mw_lag_1718_vs_pre_p,
        "reporting_lag_2017_2018_vs_post2022_p": mw_lag_1718_vs_post_p,
        "reporting_lag_2019_vs_post2022_p": mw_lag_p,
        "its_models": its_results,
        "era_forensics": era_forensics,
    }


# ==============================================================================
# MODULE 2: RISK ARCHITECTURE, MULTIVERSE aOR, WEIBULL, ADM/NAY, & DUAL-TAXONOMY ADJUDICATION
# ==============================================================================
def build_case_features(rec: dict, cohort_tag: str = "") -> dict:
    txt = full_text_of(rec)
    tl = txt.lower()
    pprobs = " | ".join(str(x) for x in (rec.get("product_problems") or []) if x).lower()
    patprobs = " | ".join(str(x) for x in (rec.get("patient_problems") or []) if x).lower()
    brand = primary_brand_of(rec).lower()
    code = primary_code_of(rec)
    blob = f"{brand} {pprobs} {patprobs} {tl}"

    dr = parse_dt(rec.get("date_received"))
    yr = dr.year if dr else 0
    era = "pre_2019" if yr < 2019 else ("y2019" if yr == 2019 else "post_2020")

    is_tex = bool(re.search(r"\btextured\b|\bbiocell\b|\bsiltex\b|\bmicrotextured\b|\bmacrotextured\b", f"{brand} {tl}"))
    is_smo = (not is_tex) and bool(re.search(r"\bsmooth\b", f"{brand} {tl}"))
    texture = "Textured" if is_tex else ("Smooth" if is_smo else "Unspecified")

    is_recon = bool(re.search(r"mastectomy|breast cancer|carcinoma|oncolog|post[- ]?mastectomy|reconstruction|reconstructive|tissue expander|prophylactic mastectomy|brca|chemotherap|radiation|radiotherapy", tl))
    is_aesth = (not is_recon) and bool(re.search(r"augmentation|cosmetic|aesthetic|mammoplasty|elective breast", tl))
    indication = "Oncologic_Reconstruction" if is_recon else ("Aesthetic_Augmentation" if is_aesth else "Unspecified")

    adm_co = bool(re.search(r"alloderm|strattice|surgimend|acellular dermal|dermal matrix|\badm\b|galaflex|seri surgical|cortiva|flexhd", tl)) or code in ("OXF", "FTM")
    blob_aff = strip_negated_malignancy(blob)
    alcl = bool(re.search(r"\balcl\b|anaplastic large cell lymphoma", blob_aff))
    scc = bool(re.search(r"squamous cell carcinoma|\bbia-scc\b", blob_aff))
    rupt = bool(re.search(r"rupture|deflation|gel leak|fluid/blood leak|leaking|shell tear", blob))
    cc = bool(re.search(r"capsular contracture|baker grade|capsular calcification", blob))
    explant = bool(re.search(r"explant|removed|removal|reoperation|re-operation|revision surgery|replaced|capsulectomy", blob))
    inf = bool(re.search(r"infection|cellulitis|abscess|sepsis|purulent|mrsa|staph|pseudomonas|antibiotic", blob))
    seroma = bool(re.search(r"seroma|fluid collection|effusion", blob))
    red_br = bool(re.search(r"red breast|erythema|hyperemia|cellulitis-like|inflammation", blob))
    necr = bool(re.search(r"necrosis|dehiscence|extrusion|exposure|eschar|flap loss|nipple loss", blob))
    bii = bool(re.search(r"breast implant illness|\bbii\b|brain fog|chronic fatigue|arthralgia|autoimmune|systemic symptom", blob))
    # Strictly clinical thermal burn / electrocautery injury (exclude bare instrument names like 'monopolar curved scissors')
    thermal = bool(re.search(r"thermal\s+(?:injury|burn|damage|necrosis)|(?:skin|flap|nipple|areola|tissue|cautery|electrical|partial[- ]thickness|full[- ]thickness)\s+burn|\bburn(?:s|ed)?\b(?!\s*out)|eschar|thermal\s+effect", f"{patprobs} {tl}"))
    conv_open = bool(re.search(r"convert(?:ed|ing|sion)?\s+to\s+open|open\s+mastectomy|open\s+procedure", blob))
    hemorrhage = bool(re.search(r"hemorrhage|haemorrhage|bleeding|hematoma|transfusion|blood loss|vascular injury", blob))

    dur_yr, dur_src = extract_implant_duration_years(rec)
    mfr_norm = normalize_mfr(primary_mfr_of(rec))
    src_code = rec.get("report_source_code") or "Unknown"
    hp = rec.get("health_professional") or "U"

    return {
        "mdr_report_key": str(rec.get("mdr_report_key")),
        "cohort_tag": cohort_tag,
        "code": code,
        "year": yr,
        "era": era,
        "event_type": rec.get("event_type") or "Unknown",
        "mfr": mfr_norm,
        "report_source": src_code,
        "is_mfr_report": int(src_code == "Manufacturer report"),
        "is_hp": int(hp == "Y"),
        "texture": texture,
        "indication": indication,
        "adm_co": int(adm_co),
        "bia_alcl": int(alcl),
        "bia_scc": int(scc),
        "rupture": int(rupt),
        "capsular_contracture": int(cc),
        "explantation": int(explant),
        "infection": int(inf),
        "seroma": int(seroma),
        "red_breast": int(red_br),
        "necrosis": int(necr),
        "bii": int(bii),
        "thermal": int(thermal),
        "conv_open": int(conv_open),
        "hemorrhage": int(hemorrhage),
        "dur_yr": dur_yr,
        "dur_src": dur_src,
        "text_len": len(txt),
    }


def fit_logit_or(df: pd.DataFrame, outcome: str, predictors: list, primary_term: str):
    sub = df[[outcome] + predictors].dropna().copy()
    if len(sub) < 40 or sub[outcome].sum() < 5 or sub[outcome].mean() > 0.99:
        return None
    X = sm.add_constant(sub[predictors].astype(float), has_constant="add")
    y = sub[outcome].astype(float)
    try:
        mod = sm.Logit(y, X).fit(disp=False, maxiter=100)
    except Exception:
        try:
            mod = sm.Logit(y, X).fit(method="bfgs", disp=False, maxiter=200)
        except Exception:
            return None
    prev = float(y.mean())
    common = prev >= 0.15
    terms = {}
    for col in predictors:
        b = float(mod.params[col])
        se = float(mod.bse[col])
        if not math.isfinite(se) or se > 10:
            continue
        or_v = math.exp(b)
        lo = math.exp(b - 1.959964 * se)
        hi = math.exp(b + 1.959964 * se)
        ev_pt, ev_ci = compute_evalue(or_v, lo, hi, common=common)
        pack = two_sided_norm_p(b / se)
        terms[col] = {
            "aOR": round(or_v, 2),
            "ci_low": round(lo, 2),
            "ci_high": round(hi, 2),
            "p_value": pack["p_value"],
            "p_log10": pack["p_log10"],
            "common_outcome_sqrt_rule": bool(common),
            "e_value_point": round(ev_pt, 2),
            "e_value_ci": round(ev_ci, 2),
        }
    return {
        "n": int(len(sub)),
        "events": int(y.sum()),
        "prevalence_pct": round(prev * 100, 1),
        "common_outcome_sqrt_rule": bool(common),
        "primary_term": primary_term,
        "terms": terms,
    }


def run_empirical_null_calibration(agg: dict, c1: str, c0: str, post_only: bool = False):
    """Extract negative-control IMDRF patient problems shared in top-100 of both cohorts (biologically unrelated
    to breast-implant fill/texture mechanics) and compute Empirical Null mu/sigma for calibrated p/q_cal."""
    neg_terms = {
        "Headache", "Dizziness", "Nausea", "Fatigue", "Insomnia", "Anxiety", "Depression",
        "Hypertension", "Arthralgia", "Myalgia", "Memory Loss/Impairment", "Alopecia",
        "Visual Disturbances", "Tinnitus", "Diarrhea", "Weight Changes", "Dyspnea",
        "Palpitations", "Dry Eyes", "Numbness", "Migraine", "Rash", "Pruritus",
        "Muscle Weakness", "Joint Swelling", "Brain Fog",
    }
    # Strictly mechanically unrelated clinical negative controls (non-local, non-BII-specific systemic/ENT/GI/CV)
    strict_nc = {
        "Hypertension", "Diarrhea", "Nausea", "Constipation", "Visual Disturbances",
        "Tinnitus", "Hearing Loss", "Urinary Tract Infection", "Headache", "Dizziness",
        "Migraine", "Dyspnea", "Palpitations", "Insomnia", "Depression", "Anxiety",
        "Alopecia", "Weight Changes", "Dry Eyes", "Hypothyroidism",
    }
    if post_only:
        n1 = agg["cohorts"][c1]["post_asr_2020_2026"]["total"]
        n0 = agg["cohorts"][c0]["post_asr_2020_2026"]["total"]
        m1 = {x["term"]: int(x["count"]) for x in agg["cohorts"][c1]["post_asr_2020_2026"].get("patient_problems", [])}
        m0 = {x["term"]: int(x["count"]) for x in agg["cohorts"][c0]["post_asr_2020_2026"].get("patient_problems", [])}
    else:
        n1 = agg["cohorts"][c1]["total"]
        n0 = agg["cohorts"][c0]["total"]
        m1 = {x["term"]: int(x["count"]) for x in agg["cohorts"][c1].get("patient_problems_top100", [])}
        m0 = {x["term"]: int(x["count"]) for x in agg["cohorts"][c0].get("patient_problems_top100", [])}

    nc_rows = []
    for term in sorted(strict_nc):
        a = m1.get(term, 0)
        c = m0.get(term, 0)
        if a >= 10 and c >= 10:
            res = exact_or_ci(a, n1 - a, c, n0 - c)
            nc_rows.append({"term": term, "a": a, "c": c, "or": res["or"], "log_or": res["log_or"], "se": res["se_log_or"]})
    if len(nc_rows) < 5:
        return {"n_controls": len(nc_rows), "mu_null": 0.0, "sigma_null": 0.25, "controls": nc_rows}
    logs = np.array([x["log_or"] for x in nc_rows])
    ses = np.array([x["se"] for x in nc_rows])
    mu = float(np.median(logs))
    mad_sd = float(1.4826 * np.median(np.abs(logs - mu)))
    tau = math.sqrt(max(0.0, mad_sd ** 2 - float(np.median(ses ** 2))))
    return {
        "n_controls": len(nc_rows),
        "mu_null": round(mu, 4),
        "sigma_null": round(max(tau, 0.05), 4),
        "median_nc_or": round(math.exp(mu), 2),
        "iqr_nc_or": [round(math.exp(float(np.percentile(logs, 25))), 2), round(math.exp(float(np.percentile(logs, 75))), 2)],
        "controls": nc_rows,
    }


def calibrate_p_empirical_null(log_or: float, se: float, mu_null: float, sigma_null: float) -> dict:
    z = (log_or - mu_null) / math.sqrt(se ** 2 + sigma_null ** 2)
    return two_sided_norm_p(z)


# ==============================================================================
# DUAL-TAXONOMY COMPUTATIONAL ADJUDICATION (PIPELINE A vs PIPELINE B vs FDA IMDRF)
# ==============================================================================
def adjudicate_death_pipeline_a(rec: dict) -> tuple:
    """Pipeline A: Deterministic Clinical-Ontology Rule Engine with Negation/Literature Guards."""
    txt = full_text_of(rec)
    tl = txt.lower()
    pat = " ".join(str(x) for x in (rec.get("patient_problems") or []) if x).lower()
    prod = " ".join(str(x) for x in (rec.get("product_problems") or []) if x).lower()
    blob = f"{pat} {prod} {tl}"

    # Indication
    if re.search(r"mastectomy|breast cancer|carcinoma|oncolog|reconstruction|expander|brca|chemotherap|radiotherap", tl):
        ind = "Oncologic_Reconstruction"
    elif re.search(r"augmentation|cosmetic|aesthetic|elective", tl):
        ind = "Aesthetic_Augmentation"
    else:
        ind = "Unspecified"

    # Attribution Tier:
    # 1. Confirmed/Probable Device-Related (BIA-ALCL death, BIA-SCC death, implant/surgical sepsis/infection, perioperative hemorrhage/PE/anesthesia/rupture complication)
    # 2. Unrelated Underlying Disease / Cancer Progression (metastatic breast cancer, non-breast cancer, unrelated cardiac/stroke/suicide/COVID/overdose/accident)
    # 3. Indeterminate / Insufficient Detail (literature abstract without causality, unknown cause of death, legal/consumer mention only)
    blob_aff = strip_negated_malignancy(blob)
    has_alcl = bool(re.search(r"\balcl\b|anaplastic large cell lymphoma", blob_aff))
    has_bia_scc = bool(re.search(r"squamous cell carcinoma|\bbia-scc\b", blob_aff))
    has_sepsis = bool(re.search(r"sepsis|septic shock|toxic shock|necrotizing fasciitis|device[- ]related infection|implant infection|mediastinitis", blob))
    has_periop = bool(re.search(r"intraoperative|during surgery|during implantation|during explant|anesthesia|pulmonary embolism|fat embolism|air embolism|hemorrhage during|bleeding during|cardiac arrest during|post[- ]?operative death|died.*after surgery", blob))
    has_unrel_ca = bool(re.search(r"metastatic breast cancer|breast cancer recurrence|recurrence of breast cancer|died of breast cancer|stage iv breast|lung cancer|pancreatic cancer|ovarian cancer|colon cancer|brain tumor|glioblastoma|leukemia|melanoma|metastatic disease|progression of (?:her |their |underlying )?cancer", tl))
    has_unrel_other = bool(re.search(r"suicide|overdose|motor vehicle|car accident|homicide|covid-?19|coronavirus|myocardial infarction|heart attack|stroke|cerebrovascular|dementia|alzheimer|unrelated to (?:the )?(?:device|implant)|not related to (?:the )?(?:device|implant)|cause of death.*unrelated", tl))
    has_unknown_only = bool(re.search(r"cause of death (?:is |was )?(?:unknown|not reported|not provided)|no (?:further |additional )?(?:information|details)|death.*unknown", tl))

    if has_alcl or has_bia_scc:
        if re.search(r"unrelated|not related|died of breast cancer|metastatic breast cancer", tl) and not re.search(r"died of (?:bia-)?alcl|dead of disease|alcl.*fatal|fatal.*alcl|succumbed.*alcl", tl):
            tier = "Unrelated_Disease"
        else:
            tier = "Device_Related"
    elif has_sepsis or has_periop:
        tier = "Device_Related"
    elif has_unrel_ca or has_unrel_other:
        tier = "Unrelated_Disease"
    elif has_unknown_only or len(tl) < 120:
        tier = "Indeterminate"
    else:
        tier = "Indeterminate"
    return tier, ind


def adjudicate_death_pipeline_b(rec: dict) -> tuple:
    """Pipeline B: Independent Weighted Lexicon & Context-Score Classifier (separate feature architecture)."""
    txt = full_text_of(rec)
    tl = txt.lower()
    pat = " ".join(str(x) for x in (rec.get("patient_problems") or []) if x).lower()
    blob = f"{pat} {tl}"

    # Indication via independent weighted scoring
    rec_score = sum(w for pat_r, w in [
        (r"mastectomy", 3), (r"reconstruct", 3), (r"breast cancer|carcinoma|dcis", 2),
        (r"expander", 2), (r"chemotherapy|radiation", 2), (r"alloderm|dermal matrix", 2),
    ] if re.search(pat_r, tl))
    aes_score = sum(w for pat_r, w in [
        (r"augmentation", 3), (r"cosmetic|aesthetic", 3), (r"elective", 2), (r"mammoplasty", 1),
    ] if re.search(pat_r, tl))
    ind = "Oncologic_Reconstruction" if rec_score >= 2 else ("Aesthetic_Augmentation" if aes_score >= 2 else "Unspecified")

    dev_score = 0.0
    unrel_score = 0.0
    blob_aff = strip_negated_malignancy(blob)
    for pat_r, w, src in [
        (r"anaplastic large cell|bia-?alcl|\balcl\b", 4.0, blob_aff),
        (r"dead of disease|succumbed|fatal.*alcl|died.*alcl|alcl.*death", 2.0, blob_aff),
        (r"septic|sepsis|toxic shock|necrotizing|abscess.*death", 3.5, blob),
        (r"embolism|intraoperative|anesthesia|hemorrhage|bleeding.*surgery|cardiac arrest.*surgery|post-?op", 3.0, blob),
        (r"squamous cell carcinoma|bia-?scc", 3.5, blob_aff),
    ]:
        if re.search(pat_r, src):
            dev_score += w
    for pat_r, w in [
        (r"metastatic|cancer progression|breast cancer.*died|died.*breast cancer|stage iv|stage 4", 3.5),
        (r"lung cancer|ovarian cancer|pancreatic|colon cancer|glioblastoma|melanoma|myeloma", 3.5),
        (r"suicide|overdose|accident|covid|stroke|myocardial infarction|heart failure|unrelated|not related to.*device", 3.5),
    ]:
        if re.search(pat_r, blob):
            unrel_score += w

    if dev_score >= 3.0 and dev_score >= unrel_score:
        tier = "Device_Related"
    elif unrel_score >= 3.0 and unrel_score > dev_score:
        tier = "Unrelated_Disease"
    else:
        tier = "Indeterminate"
    return tier, ind


def fda_imdrf_death_class(rec: dict) -> str:
    """Baseline FDA structured-code proxy (using ONLY structured product_problems + patient_problems, no narrative)."""
    pprobs = " ".join(str(x) for x in (rec.get("product_problems") or []) if x).lower()
    patprobs = " ".join(str(x) for x in (rec.get("patient_problems") or []) if x).lower()
    if any(k in patprobs for k in ("lymphoma", "alcl", "sepsis", "hemorrhage", "embolism", "infection")):
        return "Device_Related"
    if any(k in pprobs for k in ("rupture", "leak", "break", "detachment", "rejection", "incompatibility")):
        return "Device_Related"
    if "without identified device" in pprobs or "no apparent" in pprobs or "unknown" in pprobs:
        return "Indeterminate"
    return "Indeterminate"


def adjudicate_nonfatal_pipeline_a(rec: dict) -> tuple:
    """Pipeline A (Rule Engine): 4-level clinical harm scale anchored strictly to narrative/patient harm
    (guards explicitly against pre-use/bench device failures with 'no patient involvement' or 'prior to implantation'):
      L1 = No patient harm / pre-use catch / bench defect / no patient involvement
      L2 = Minor/non-surgical clinical complication (pain, mild erythema/seroma/infection/thermal irritation managed medically)
      L3 = Major surgical morbidity (in-vivo explantation/reoperation/capsulectomy, conversion to open, necrosis/dehiscence, hospitalization, confirmed in-vivo rupture/deflation)
      L4 = Life-threatening or malignant complication (BIA-ALCL, BIA-SCC, sepsis, severe hemorrhage/vascular injury, PE/organ injury)"""
    txt = full_text_of(rec)
    tl = txt.lower()
    pat = " ".join(str(x) for x in (rec.get("patient_problems") or []) if x).lower()
    # Explicitly exclude bare product_problems so pre-use 'Material Rupture' with 'No Patient Involvement' is NOT misclassified as surgical harm!
    clin_blob = f"{pat} {tl}"

    if re.search(r"mastectomy|breast cancer|carcinoma|reconstruction|expander|brca|chemotherap|radiotherap|alloderm|dermal matrix", tl) or primary_code_of(rec) in ("LCJ", "OXF", "FTM", "NAY"):
        ind = "Oncologic_Reconstruction"
    elif re.search(r"augmentation|cosmetic|aesthetic", tl):
        ind = "Aesthetic_Augmentation"
    else:
        ind = "Unspecified"

    explicit_no_harm = bool(re.search(
        r"no patient involvement|no consequences or impact to patient|no known impact or consequence|no clinical signs, symptoms or conditions|no patient harm|no adverse (?:patient )?effect|no injury to (?:the )?patient|prior to (?:use|implantation|insertion|surgery)|before (?:implantation|insertion|surgery)|out of the (?:box|package)|during preparation|device was not implanted|never implanted|replaced with (?:another|a backup|a new) (?:implant|device|instrument) (?:during|prior|before)",
        clin_blob,
    ))
    invivo_major = bool(re.search(
        r"explant(?:ed|ation)|capsulectomy|reoperation|re-operation|revision surgery|surgical intervention|convert(?:ed|sion)?\s+to\s+open|flap necrosis|skin necrosis|nipple necrosis|\bnecrosis\b|wound dehiscence|\bdehiscence\b|\bextrusion\b|implant exposure|hospitaliz|debridement|abscess.*drain|baker grade (?:iii|iv|3|4)|(?:in vivo|patient(?:'s)?|bilateral|left|right)\s+(?:implant\s+)?(?:rupture|deflation)|(?:underwent|scheduled for|required)\s+(?:implant\s+)?(?:removal|replacement|explant)",
        clin_blob,
    ))
    invivo_minor = bool(re.search(
        r"\bseroma\b|\binfection\b|\bcellulitis\b|\berythema\b|red breast|capsular contracture|\bhematoma\b|thermal (?:injury|burn)|skin burn|breast implant illness|\bbii\b|\bpain\b|\bswelling\b|\brash\b|\bfatigue\b|\barthralgia\b|asymmetry|malposition|rippling|palpability",
        clin_blob,
    ))

    clin_aff = strip_negated_malignancy(clin_blob)
    if re.search(r"\balcl\b|anaplastic large cell lymphoma|bia-?scc|squamous cell carcinoma", clin_aff) or re.search(r"\bsepsis\b|septic shock|life[- ]threatening|vascular injury|artery injury|vessel perforation|pneumothorax|pulmonary embolism|blood transfusion", clin_blob):
        lvl = 4
    elif invivo_major and not (explicit_no_harm and not re.search(r"explant|capsulectomy|reoperation|necrosis|dehiscence|converted to open|hospitaliz", tl)):
        lvl = 3
    elif explicit_no_harm and not invivo_major and not invivo_minor:
        lvl = 1
    elif invivo_minor and not (explicit_no_harm and re.search(r"no patient involvement|no consequences or impact to patient|no clinical signs", pat) and not re.search(r"patient (?:experienced|developed|reported|had|presented)", tl)):
        lvl = 2
    else:
        lvl = 1
    return lvl, ind


def adjudicate_nonfatal_pipeline_b(rec: dict) -> tuple:
    """Pipeline B (Independent Weighted Narrative-Context Scorer): Separate feature weights for 4-level harm scale."""
    txt = full_text_of(rec)
    tl = txt.lower()
    pat = " ".join(str(x) for x in (rec.get("patient_problems") or []) if x).lower()
    clin_blob = f"{pat} {tl}"

    rec_sc = sum(1 for k in ("mastectomy", "reconstruct", "cancer", "expander", "alloderm", "dermal matrix", "carcinoma") if k in tl)
    aes_sc = sum(1 for k in ("augmentation", "cosmetic", "aesthetic") if k in tl)
    ind = "Oncologic_Reconstruction" if (rec_sc >= 1 or primary_code_of(rec) in ("LCJ", "OXF", "NAY")) else ("Aesthetic_Augmentation" if aes_sc >= 1 else "Unspecified")

    no_harm_pen = 0.0
    for r, w in [
        (r"no patient involvement|no consequences or impact|no known impact", 3.5),
        (r"no clinical signs, symptoms or conditions|no patient harm|no adverse effect", 2.5),
        (r"prior to (?:use|implantation|insertion)|never implanted|out of the (?:box|package)|during prep", 3.0),
    ]:
        if re.search(r, clin_blob):
            no_harm_pen += w

    clin_aff = strip_negated_malignancy(clin_blob)
    s4 = 0.0
    for r, w, src in [
        (r"anaplastic large cell|\balcl\b", 4.0, clin_aff),
        (r"squamous cell|bia-?scc", 4.0, clin_aff),
        (r"\bsepsis\b|septic shock", 3.5, clin_blob),
        (r"pneumothorax|vessel perforation|vascular injury|transfusion|embolism", 3.5, clin_blob),
    ]:
        if re.search(r, src):
            s4 += w
    s3 = sum(w for r, w in [
        (r"explant(?:ed|ation)|capsulectomy", 3.5),
        (r"reoperation|re-operation|revision surgery|debridement|hospitaliz", 3.0),
        (r"necrosis|dehiscence|extrusion|converted to open", 3.0),
        (r"(?:underwent|required|scheduled for)\s+(?:implant\s+)?(?:removal|replacement)", 3.0),
        (r"(?:left|right|bilateral|patient(?:'s)?)\s+(?:breast\s+)?(?:implant\s+)?(?:rupture|deflation)", 2.5),
    ] if re.search(r, clin_blob))
    s2 = sum(w for r, w in [
        (r"\bseroma\b|\bhematoma\b|\binfection\b|\bcellulitis\b", 2.0),
        (r"capsular contracture|red breast|\berythema\b|thermal (?:injury|burn)|skin burn", 2.0),
        (r"\bpain\b|\bswelling\b|\brash\b|\bfatigue\b|asymmetry|malposition", 1.5),
    ] if re.search(r, clin_blob))

    if s4 >= 3.5:
        lvl = 4
    elif s3 >= 2.5 and (s3 > no_harm_pen or s3 >= 3.0):
        lvl = 3
    elif s2 >= 1.5 and s2 >= no_harm_pen * 0.6:
        lvl = 2
    else:
        lvl = 1
    return lvl, ind


def fda_structured_nonfatal_level(rec: dict) -> int:
    """Baseline FDA structured event_type + patient_problems proxy (without narrative reading)."""
    et = (rec.get("event_type") or "").lower()
    pat = " ".join(str(x) for x in (rec.get("patient_problems") or []) if x).lower()
    if any(k in pat for k in ("lymphoma", "cancer", "sepsis", "pneumothorax", "hemorrhage")):
        return 4
    if et == "malfunction":
        return 1
    if any(k in pat for k in ("necrosis", "dehiscence", "rupture", "capsular contracture", "extrusion")):
        return 3
    if et == "injury" or (pat and "no known" not in pat and "no clinical signs" not in pat):
        return 2
    return 1


def run_module2(agg: dict, case_pools: dict):
    print("[Module 2] Running Disproportionality, Multiverse aOR, Weibull, ADM/NAY & Dual-Taxonomy Adjudication...", flush=True)

    # 1. Full-Corpus Active-Comparator Disproportionality (All-Years & Post-ASR 2020-2026) + Empirical Null Calibration
    emp_null_fill_all = run_empirical_null_calibration(agg, "FTR_Silicone", "FWM_Saline", post_only=False)
    emp_null_fill_post = run_empirical_null_calibration(agg, "FTR_Silicone", "FWM_Saline", post_only=True)
    emp_null_tex_all = run_empirical_null_calibration(agg, "Textured_All", "Smooth_All", post_only=False)
    emp_null_tex_post = run_empirical_null_calibration(agg, "Textured_All", "Smooth_All", post_only=True)

    comparisons = {}
    ep_list = ["rupture_deflation", "capsular_contracture", "explantation_reop", "infection", "seroma", "red_breast_erythema", "necrosis_dehiscence", "bia_alcl", "bia_scc", "bii_systemic"]

    def _comp_pair(c1, c0, post=False, enull=None, extra_death=True):
        out = {}
        n1 = agg["cohorts"][c1]["post_asr_2020_2026"]["total"] if post else agg["cohorts"][c1]["total"]
        n0 = agg["cohorts"][c0]["post_asr_2020_2026"]["total"] if post else agg["cohorts"][c0]["total"]
        ep1 = agg["cohorts"][c1]["composite_endpoints_post_2020_2026" if post else "composite_endpoints_all"]
        ep0 = agg["cohorts"][c0]["composite_endpoints_post_2020_2026" if post else "composite_endpoints_all"]
        if extra_death:
            ev1 = {x["term"]: x["count"] for x in (agg["cohorts"][c1]["post_asr_2020_2026"]["event_type"] if post else agg["cohorts"][c1]["event_type"])}
            ev0 = {x["term"]: x["count"] for x in (agg["cohorts"][c0]["post_asr_2020_2026"]["event_type"] if post else agg["cohorts"][c0]["event_type"])}
            a, c = int(ev1.get("Death", 0)), int(ev0.get("Death", 0))
            r = exact_or_ci(a, n1 - a, c, n0 - c)
            if enull:
                cal = calibrate_p_empirical_null(r["log_or"], r["se_log_or"], enull["mu_null"], enull["sigma_null"])
                r["p_calibrated"] = cal["p_value"]
                r["p_calibrated_log10"] = cal["p_log10"]
            out["death"] = r
        for ep in ep_list:
            if ep in ep1 and ep in ep0:
                a, c = int(ep1[ep]), int(ep0[ep])
                r = exact_or_ci(a, n1 - a, c, n0 - c)
                if enull:
                    cal = calibrate_p_empirical_null(r["log_or"], r["se_log_or"], enull["mu_null"], enull["sigma_null"])
                    r["p_calibrated"] = cal["p_value"]
                    r["p_calibrated_log10"] = cal["p_log10"]
                out[ep] = r
        return out

    comparisons["silicone_vs_saline_all"] = _comp_pair("FTR_Silicone", "FWM_Saline", post=False, enull=emp_null_fill_all)
    comparisons["silicone_vs_saline_post2020"] = _comp_pair("FTR_Silicone", "FWM_Saline", post=True, enull=emp_null_fill_post)
    comparisons["textured_vs_smooth_all"] = _comp_pair("Textured_All", "Smooth_All", post=False, enull=emp_null_tex_all)
    comparisons["textured_vs_smooth_post2020"] = _comp_pair("Textured_All", "Smooth_All", post=True, enull=emp_null_tex_post)
    comparisons["textured_vs_smooth_silicone_only"] = _comp_pair("Textured_FTR", "Smooth_FTR", post=False, enull=emp_null_tex_all)
    comparisons["textured_vs_smooth_saline_only"] = _comp_pair("Textured_FWM", "Smooth_FWM", post=False, enull=emp_null_tex_all)
    comparisons["oxf_adm_vs_silicone"] = _comp_pair("OXF_ADM", "FTR_Silicone", post=False)
    comparisons["ftm_mesh_vs_silicone"] = _comp_pair("FTM_BreastMesh", "FTR_Silicone", post=False)
    comparisons["lcj_expander_vs_silicone"] = _comp_pair("LCJ_Expander", "FTR_Silicone", post=False)

    # 2. Case-Level Multivariable Logistic Regression (aOR) + Sensitivity Multiverse
    # Combine deduplicated implant case pool (ftr + fwm + textured + smooth + alcl)
    raw_pool = {}
    for tag in ("ftr", "fwm", "textured", "smooth", "alcl", "malfunctions"):
        for r in case_pools[tag]:
            k = str(r.get("mdr_report_key"))
            if k not in raw_pool:
                raw_pool[k] = build_case_features(r, cohort_tag=tag)
    df_cases = pd.DataFrame(list(raw_pool.values()))
    df_cases["is_silicone"] = (df_cases["code"] == "FTR").astype(int)
    df_cases["is_textured"] = (df_cases["texture"] == "Textured").astype(int)
    df_cases["is_post2020"] = (df_cases["era"] == "post_2020").astype(int)
    df_cases["is_2019"] = (df_cases["era"] == "y2019").astype(int)
    df_cases["is_allergan"] = (df_cases["mfr"] == "Allergan/AbbVie").astype(int)
    df_cases["is_recon"] = (df_cases["indication"] == "Oncologic_Reconstruction").astype(int)

    # Known-surface rows. The dedicated ALCL download is an exposure-selected oversample and is
    # excluded from every model that is allowed to inform the manuscript. It is retained only as a
    # diagnostic of how far that oversample moves the case-level odds ratio.
    df_surf_enriched = df_cases[df_cases["texture"].isin(["Textured", "Smooth"])].copy()
    design_keys = {str(r.get("mdr_report_key")) for r in (case_pools["textured"] + case_pools["smooth"])}
    df_surf = df_cases[df_cases["mdr_report_key"].isin(design_keys) & df_cases["texture"].isin(["Textured", "Smooth"])].copy()
    # Silicone-versus-saline models use the implant multi-era download only, not the ALCL oversample.
    base_keys = {str(r["mdr_report_key"]) for r in (case_pools["ftr"] + case_pools["fwm"])}
    df_base = df_cases[df_cases["mdr_report_key"].isin(base_keys)].copy()
    n_tex = int(agg["cohorts"]["Textured_All"]["total"])
    n_smo = int(agg["cohorts"]["Smooth_All"]["total"])
    a_tex = int(agg["cohorts"]["Textured_All"]["composite_endpoints_all"]["bia_alcl"])
    a_smo = int(agg["cohorts"]["Smooth_All"]["composite_endpoints_all"]["bia_alcl"])
    corpus_alcl_prev = (a_tex + a_smo) / (n_tex + n_smo) if (n_tex + n_smo) else None

    enriched_alcl = fit_logit_or(df_surf_enriched, "bia_alcl", ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"], "is_textured")
    multivar = {
        "case_pool_n": int(len(df_cases)),
        "known_surface_n": int(len(df_surf)),
        "enriched_surface_n": int(len(df_surf_enriched)),
        "base_multiera_implant_n": int(len(df_base)),
        "primary_estimand": "full_corpus_reporting_odds_ratio",
        "case_level_models_are_exploratory": True,
        "sampling_diagnostic_alcl": {
            "full_corpus_events": a_tex + a_smo,
            "full_corpus_surface_reports": n_tex + n_smo,
            "full_corpus_prevalence_pct": round(corpus_alcl_prev * 100, 2) if corpus_alcl_prev is not None else None,
            "design_slice_n": int(len(df_surf)),
            "design_slice_events": int(df_surf["bia_alcl"].sum()) if len(df_surf) else 0,
            "design_slice_prevalence_pct": round(float(df_surf["bia_alcl"].mean()) * 100, 2) if len(df_surf) else None,
            "enriched_slice_n": int(len(df_surf_enriched)),
            "enriched_slice_events": int(df_surf_enriched["bia_alcl"].sum()) if len(df_surf_enriched) else 0,
            "enriched_slice_prevalence_pct": round(float(df_surf_enriched["bia_alcl"].mean()) * 100, 2) if len(df_surf_enriched) else None,
            "note": "The dedicated ALCL download is not a probability sample of surface-labeled reports. Case-level odds ratios, including the enriched model, are not primary estimates.",
        },
        "textured_vs_smooth_bia_alcl": fit_logit_or(df_surf, "bia_alcl", ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"], "is_textured"),
        "textured_vs_smooth_bia_alcl_enriched_not_primary": enriched_alcl,
        "textured_vs_smooth_seroma": fit_logit_or(df_surf, "seroma", ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"], "is_textured"),
        "textured_vs_smooth_cc": fit_logit_or(df_surf, "capsular_contracture", ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"], "is_textured"),
        "silicone_vs_saline_cc": fit_logit_or(df_base, "capsular_contracture", ["is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"], "is_silicone"),
        "silicone_vs_saline_rupture": fit_logit_or(df_base, "rupture", ["is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"], "is_silicone"),
        "silicone_vs_saline_infection": fit_logit_or(df_base, "infection", ["is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"], "is_silicone"),
    }

    # Sensitivity Multiverse (8 specifications for Textured -> BIA-ALCL & 8 specifications for Silicone -> Capsular Contracture)
    mv_specs_alcl = [
        ("Primary Full Known-Surface Adjusted", df_surf, ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"]),
        ("Post-ASR Steady State (2020-2026)", df_surf[df_surf["era"] == "post_2020"], ["is_textured", "is_silicone", "is_allergan", "is_recon", "is_mfr_report"]),
        ("Pre-2020 Era (2005-2019)", df_surf[df_surf["era"] != "post_2020"], ["is_textured", "is_silicone", "is_allergan", "is_recon", "is_mfr_report"]),
        ("Silicone Implants Only (FTR)", df_surf[df_surf["code"] == "FTR"], ["is_textured", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"]),
        ("Manufacturer Reports Only", df_surf[df_surf["is_mfr_report"] == 1], ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon"]),
        ("Health Professional Reports Only", df_surf[df_surf["is_hp"] == 1], ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon"]),
        ("Non-Allergan Manufacturers Only", df_surf[df_surf["is_allergan"] == 0], ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_recon", "is_mfr_report"]),
        ("Oncologic Reconstruction Only", df_surf[df_surf["is_recon"] == 1], ["is_textured", "is_silicone", "is_post2020", "is_2019", "is_allergan", "is_mfr_report"]),
    ]
    mv_alcl_out = []
    for label, sdf, preds in mv_specs_alcl:
        fit = fit_logit_or(sdf, "bia_alcl", preds, "is_textured")
        if fit and "is_textured" in fit["terms"]:
            t = fit["terms"]["is_textured"]
            mv_alcl_out.append({"spec": label, "n": fit["n"], "events": fit["events"], "prev_pct": fit["prevalence_pct"], **t})

    mv_specs_cc = [
        ("Primary Multi-Era Base Adjusted", df_base, ["is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon", "is_mfr_report"]),
        ("Post-ASR Steady State (2020-2026)", df_base[df_base["era"] == "post_2020"], ["is_silicone", "is_allergan", "is_recon", "is_mfr_report"]),
        ("Pre-ASR Era (2005-2018)", df_base[df_base["era"] == "pre_2019"], ["is_silicone", "is_allergan", "is_recon", "is_mfr_report"]),
        ("Manufacturer Reports Only", df_base[df_base["is_mfr_report"] == 1], ["is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon"]),
        ("Health Professional Reports Only", df_base[df_base["is_hp"] == 1], ["is_silicone", "is_post2020", "is_2019", "is_allergan", "is_recon"]),
        ("Allergan/AbbVie Only", df_base[df_base["is_allergan"] == 1], ["is_silicone", "is_post2020", "is_2019", "is_recon", "is_mfr_report"]),
        ("Mentor/J&J Only", df_base[df_base["mfr"] == "Mentor/J&J"], ["is_silicone", "is_post2020", "is_2019", "is_recon", "is_mfr_report"]),
        ("Oncologic Reconstruction Only", df_base[df_base["is_recon"] == 1], ["is_silicone", "is_post2020", "is_2019", "is_allergan", "is_mfr_report"]),
    ]
    mv_cc_out = []
    for label, sdf, preds in mv_specs_cc:
        fit = fit_logit_or(sdf, "capsular_contracture", preds, "is_silicone")
        if fit and "is_silicone" in fit["terms"]:
            t = fit["terms"]["is_silicone"]
            mv_cc_out.append({"spec": label, "n": fit["n"], "events": fit["events"], "prev_pct": fit["prevalence_pct"], **t})

    # 3. Weibull Implant-to-Event Failure Horizon Modeling (strictly duration > 0!)
    weibull_groups = {
        "FTR_Silicone_Rupture": [r for r in df_base.to_dict("records") if r["code"] == "FTR" and r["rupture"] == 1 and r["dur_yr"] is not None],
        "FWM_Saline_Deflation": [r for r in df_base.to_dict("records") if r["code"] == "FWM" and r["rupture"] == 1 and r["dur_yr"] is not None],
        "FTR_Capsular_Contracture": [r for r in df_base.to_dict("records") if r["code"] == "FTR" and r["capsular_contracture"] == 1 and r["dur_yr"] is not None],
        "BIA_ALCL": [build_case_features(r, "alcl") for r in case_pools["alcl"]],
        "LCJ_Expander": [build_case_features(r, "lcj") for r in case_pools["lcj"]],
        "OXF_FTM_ADM_Mesh": [build_case_features(r, "adm") for r in (case_pools["oxf"] + case_pools["ftm"])],
    }
    weibull_out = {}
    for gname, rows in weibull_groups.items():
        kept = [x for x in rows if x.get("dur_yr") is not None and 0.02 <= x["dur_yr"] <= 35.0]
        vals = np.array([x["dur_yr"] for x in kept], dtype=float)
        if len(vals) >= 15:
            beta, loc, eta = stats.weibull_min.fit(vals, floc=0)
            srcs = Counter(x.get("dur_src") or "unknown" for x in kept)
            n_proxy = int(srcs.get("mfg_to_event", 0))
            if beta < 0.9:
                shape_note = "Front-loaded recorded intervals (shape below 0.9)."
            elif beta <= 1.15:
                shape_note = "Recorded intervals are close to exponential (shape near 1)."
            else:
                shape_note = "Recorded intervals are right-shifted (shape above 1)."
            weibull_out[gname] = {
                "n_valid": int(len(vals)),
                "median_yr": round(float(np.median(vals)), 2),
                "iqr_low_yr": round(float(np.percentile(vals, 25)), 2),
                "iqr_high_yr": round(float(np.percentile(vals, 75)), 2),
                "weibull_shape_beta": round(float(beta), 2),
                "weibull_scale_eta_yr": round(float(eta), 2),
                "duration_source_counts": dict(srcs),
                "manufacture_date_proxy_n": n_proxy,
                "manufacture_date_proxy_pct": round(n_proxy / len(vals) * 100, 1),
                "estimand": "distribution_of_positive_recorded_intervals_among_reports_with_a_usable_date",
                "population_hazard": False,
                "failure_regime": shape_note + " These dates are not a hazard for an implanted population: reports without a date are absent, and manufacture date is only a proxy for implantation.",
            }

    # 4. Dedicated OXF/FTM ADM & NAY Robotic Mastectomy Submodule (with True Robotic Breast Procedure Audit!)
    nay_broad = case_pools["nay_broad_167"]
    nay_strict = case_pools["nay_strict_141"]
    nay_strict_keys = {str(r["mdr_report_key"]) for r in nay_strict}
    nay_broad_keys = {str(r["mdr_report_key"]) for r in nay_broad}
    # Audit inside strict 141 to separate genuine robotic breast/mastectomy procedures from non-breast thoracic/GI/gyn procedures mentioning prior mastectomy in PMH!
    non_breast_proc_re = re.compile(r"lobectomy|pneumonectomy|esophagectomy|thymectomy|mitral valve|cabg|hysterectomy|colectomy|prostatectomy|nephrectomy|cholecystectomy|hernia repair|gastrectomy|pancreatectomy|whipple|sacrocolpopexy|oophorectomy|thyroidectomy", re.I)
    true_breast_proc_re = re.compile(r"robotic.{0,25}(?:nipple[- ]sparing|skin[- ]sparing|total|bilateral|unilateral|prophylactic)?\s*mastectomy|\brnsm\b|mastectomy.{0,25}da vinci|da vinci.{0,35}mastectomy|nipple[- ]sparing mastectomy|breast reconstruction|robotic breast|axillary lymph node", re.I)

    nay_confirmed_rnsm = []
    nay_nonbreast_pmh = []
    for r in nay_strict:
        tl = full_text_of(r).lower()
        is_nb = bool(non_breast_proc_re.search(tl)) and not bool(true_breast_proc_re.search(tl))
        if is_nb:
            nay_nonbreast_pmh.append(r)
        else:
            nay_confirmed_rnsm.append(r)

    nay_s_feats = [build_case_features(r, "nay_strict") for r in nay_strict]
    nay_conf_feats = [build_case_features(r, "nay_confirmed_rnsm") for r in nay_confirmed_rnsm]
    nay_nb_feats = [build_case_features(r, "nay_nonbreast") for r in case_pools["nay_nonbreast"]]
    oxf_feats = [build_case_features(r, "oxf") for r in case_pools["oxf"]]
    ftm_feats = [build_case_features(r, "ftm") for r in case_pools["ftm"]]

    def _sub_profile(feats):
        n = len(feats)
        out = {"n": n}
        for k in ("infection", "seroma", "red_breast", "necrosis", "explantation", "thermal", "conv_open", "hemorrhage", "capsular_contracture", "bia_alcl"):
            cnt = sum(x[k] for x in feats)
            pct, lo, hi = clopper_pearson(cnt, n)
            out[k] = {"count": cnt, "pct": pct, "ci_low": lo, "ci_high": hi}
        ev_c = Counter(x["event_type"] for x in feats)
        out["deaths"] = ev_c.get("Death", 0)
        out["injuries"] = ev_c.get("Injury", 0)
        out["malfunctions"] = ev_c.get("Malfunction", 0)
        out["injury_pct_cp"] = clopper_pearson(ev_c.get("Injury", 0), n)
        return out

    nay_sub = {
        "broad_step0_n": len(nay_broad),
        "strict_breast_mastectomy_n": len(nay_strict),
        "confirmed_primary_breast_proc_n": len(nay_confirmed_rnsm),
        "non_breast_pmh_inside_strict_n": len(nay_nonbreast_pmh),
        "non_breast_port_excluded_from_broad_n": len(nay_broad_keys - nay_strict_keys),
        "non_breast_port_excluded_pct": round(len(nay_broad_keys - nay_strict_keys) / max(len(nay_broad), 1) * 100, 1),
        "strict_profile": _sub_profile(nay_s_feats),
        "confirmed_rnsm_profile": _sub_profile(nay_conf_feats),
        "nonbreast_sample_profile": _sub_profile(nay_nb_feats),
        "strict_vs_all_nay_injury_or": exact_or_ci(
            sum(1 for x in nay_s_feats if x["event_type"] == "Injury"),
            len(nay_s_feats) - sum(1 for x in nay_s_feats if x["event_type"] == "Injury"),
            {x["term"]: x["count"] for x in agg["cohorts"]["NAY_All"]["event_type"]}.get("Injury", 0) - sum(1 for x in nay_s_feats if x["event_type"] == "Injury"),
            agg["cohorts"]["NAY_All"]["total"] - len(nay_s_feats) - ({x["term"]: x["count"] for x in agg["cohorts"]["NAY_All"]["event_type"]}.get("Injury", 0) - sum(1 for x in nay_s_feats if x["event_type"] == "Injury")),
        ),
        "strict_vs_nonbreast_sample_thermal_or": exact_or_ci(
            sum(x["thermal"] for x in nay_s_feats), len(nay_s_feats) - sum(x["thermal"] for x in nay_s_feats),
            sum(x["thermal"] for x in nay_nb_feats), len(nay_nb_feats) - sum(x["thermal"] for x in nay_nb_feats),
        ),
        "strict_vs_nonbreast_sample_necrosis_or": exact_or_ci(
            sum(x["necrosis"] for x in nay_s_feats), len(nay_s_feats) - sum(x["necrosis"] for x in nay_s_feats),
            sum(x["necrosis"] for x in nay_nb_feats), len(nay_nb_feats) - sum(x["necrosis"] for x in nay_nb_feats),
        ),
        "strict_vs_nonbreast_sample_conv_open_or": exact_or_ci(
            sum(x["conv_open"] for x in nay_s_feats), len(nay_s_feats) - sum(x["conv_open"] for x in nay_s_feats),
            sum(x["conv_open"] for x in nay_nb_feats), len(nay_nb_feats) - sum(x["conv_open"] for x in nay_nb_feats),
        ),
    }

    adm_sub = {
        "oxf_profile": _sub_profile(oxf_feats),
        "ftm_breast_profile": _sub_profile(ftm_feats),
        "oxf_top_brands": Counter(primary_brand_of(r) for r in case_pools["oxf"]).most_common(6),
        "ftm_top_brands": Counter(primary_brand_of(r) for r in case_pools["ftm"]).most_common(6),
    }

    # 5. Reproducible Dual-Taxonomy Computational Narrative Adjudication
    # Arm A: ALL 221 6-code deaths (and exact 214 FTR+FWM implant deaths!)
    # Arm B: 200 stratified non-fatal/malfunction breast-device reports:
    #        80 FDA-labeled Malfunctions (50 FTR/FWM + 15 LCJ + 15 NAY strict) +
    #        120 FDA-labeled Injuries (30 FTR + 30 FWM + 20 LCJ + 15 OXF + 15 FTM + 10 NAY strict)
    adj_rows = []
    # Deduplicate all deaths (prefer stage1_all_deaths_6codes which has full fields; verify 214 FTR+FWM match!)
    deaths_all = list({str(r["mdr_report_key"]): r for r in case_pools["deaths_6"]}.values())
    deaths_all.sort(key=lambda r: (primary_code_of(r), str(r.get("date_received") or ""), str(r.get("mdr_report_key"))))

    d_pa, d_pb, d_fda, d_cons, d_ind_a, d_ind_b = [], [], [], [], [], []
    d214_pa, d214_pb, d214_fda, d214_cons = [], [], [], []
    for r in deaths_all:
        code = primary_code_of(r)
        t_a, ind_a = adjudicate_death_pipeline_a(r)
        t_b, ind_b = adjudicate_death_pipeline_b(r)
        t_fda = fda_imdrf_death_class(r)
        # Deterministic consensus tie-breaker: agree -> shared; else if one is Device_Related & text has ALCL/sepsis/periop -> Device_Related, else Unrelated if metastatic/unrelated, else Indeterminate
        if t_a == t_b:
            cons = t_a
        elif "Device_Related" in (t_a, t_b) and re.search(r"\balcl\b|anaplastic large cell|sepsis|embolism|intraoperative", strip_negated_malignancy(full_text_of(r)), re.I):
            cons = "Device_Related"
        elif "Unrelated_Disease" in (t_a, t_b) and re.search(r"metastatic|suicide|overdose|unrelated|not related", full_text_of(r), re.I):
            cons = "Unrelated_Disease"
        else:
            cons = "Indeterminate"
        ind_cons = ind_a if ind_a == ind_b else (ind_a if ind_a != "Unspecified" else ind_b)
        d_pa.append(t_a); d_pb.append(t_b); d_fda.append(t_fda); d_cons.append(cons)
        d_ind_a.append(ind_a); d_ind_b.append(ind_b)
        if code in ("FTR", "FWM"):
            d214_pa.append(t_a); d214_pb.append(t_b); d214_fda.append(t_fda); d214_cons.append(cons)
        adj_rows.append({
            "arm": "ArmA_Deaths_Census",
            "mdr_report_key": str(r.get("mdr_report_key")),
            "product_code": code,
            "date_received": r.get("date_received") or "",
            "fda_event_type": r.get("event_type") or "Death",
            "manufacturer": normalize_mfr(primary_mfr_of(r)),
            "pipeline_a_class": t_a,
            "pipeline_b_class": t_b,
            "consensus_class": cons,
            "fda_structured_proxy": t_fda,
            "indication_consensus": ind_cons,
            "narrative_snippet": re.sub(r"\s+", " ", full_text_of(r))[:260],
        })

    # Arm B: Deterministic stratified 200 non-fatal/malfunction sample (seeded RNG = 202606)
    rng = np.random.default_rng(202606)

    def _pick(pool, pred, k):
        cands = [r for r in pool if pred(r) and len(full_text_of(r)) >= 40]
        cands = sorted({str(r["mdr_report_key"]): r for r in cands}.values(), key=lambda x: str(x["mdr_report_key"]))
        if len(cands) <= k:
            return cands
        idx = rng.choice(len(cands), size=k, replace=False)
        return [cands[i] for i in sorted(idx)]

    arm_b_sample = []
    # 80 Malfunctions (50 FTR/FWM + 15 LCJ + 15 NAY strict)
    arm_b_sample.extend(_pick(case_pools["malfunctions"], lambda r: r.get("event_type") == "Malfunction", 50))
    arm_b_sample.extend(_pick(case_pools["lcj"], lambda r: r.get("event_type") == "Malfunction", 15))
    arm_b_sample.extend(_pick(case_pools["nay_strict_141"], lambda r: r.get("event_type") == "Malfunction", 15))
    # 120 Injuries (30 FTR + 30 FWM + 20 LCJ + 15 OXF + 15 FTM + 10 NAY strict)
    arm_b_sample.extend(_pick(case_pools["ftr"], lambda r: r.get("event_type") == "Injury", 30))
    arm_b_sample.extend(_pick(case_pools["fwm"], lambda r: r.get("event_type") == "Injury", 30))
    arm_b_sample.extend(_pick(case_pools["lcj"], lambda r: r.get("event_type") == "Injury", 20))
    arm_b_sample.extend(_pick(case_pools["oxf"], lambda r: r.get("event_type") == "Injury", 15))
    arm_b_sample.extend(_pick(case_pools["ftm"], lambda r: r.get("event_type") == "Injury", 15))
    arm_b_sample.extend(_pick(case_pools["nay_strict_141"], lambda r: r.get("event_type") == "Injury", 10))
    # Verify exact 200 unique keys
    arm_b_dedup = list({str(r["mdr_report_key"]): r for r in arm_b_sample}.values())[:200]

    nf_pa, nf_pb, nf_fda, nf_cons = [], [], [], []
    malf_cons, malf_codes = [], []
    ind_by_code = defaultdict(Counter)
    for r in arm_b_dedup:
        code = primary_code_of(r)
        la, ia = adjudicate_nonfatal_pipeline_a(r)
        lb, ib = adjudicate_nonfatal_pipeline_b(r)
        lf = fda_structured_nonfatal_level(r)
        cons_l = la if la == lb else int(round((la + lb) / 2.0))
        ind_c = ia if ia == ib else (ia if ia != "Unspecified" else ib)
        nf_pa.append(la); nf_pb.append(lb); nf_fda.append(lf); nf_cons.append(cons_l)
        ind_by_code[code][ind_c] += 1
        if r.get("event_type") == "Malfunction":
            malf_cons.append(cons_l)
            malf_codes.append(code)
        adj_rows.append({
            "arm": "ArmB_NonFatal_Malfunction_200",
            "mdr_report_key": str(r.get("mdr_report_key")),
            "product_code": code,
            "date_received": r.get("date_received") or "",
            "fda_event_type": r.get("event_type") or "",
            "manufacturer": normalize_mfr(primary_mfr_of(r)),
            "pipeline_a_class": f"L{la}",
            "pipeline_b_class": f"L{lb}",
            "consensus_class": f"L{cons_l}",
            "fda_structured_proxy": f"L{lf}",
            "indication_consensus": ind_c,
            "narrative_snippet": re.sub(r"\s+", " ", full_text_of(r))[:260],
        })

    # Write auditable adjudication CSV!
    adj_df = pd.DataFrame(adj_rows)
    adj_df.to_csv(RES_DIR / "adjudication_breast_devices.csv", index=False)

    d_cons_c = Counter(d_cons)
    d214_cons_c = Counter(d214_cons)
    malf_n = len(malf_cons)
    malf_any_harm = sum(1 for x in malf_cons if x >= 2)
    malf_major_harm = sum(1 for x in malf_cons if x >= 3)
    malf_by_code_summary = {}
    for mc in sorted(set(malf_codes)):
        sub_m = [lv for lv, c in zip(malf_cons, malf_codes) if c == mc]
        any_n = sum(1 for x in sub_m if x >= 2)
        maj_n = sum(1 for x in sub_m if x >= 3)
        any_pct, any_lo, any_hi = clopper_pearson(any_n, len(sub_m))
        maj_pct, maj_lo, maj_hi = clopper_pearson(maj_n, len(sub_m))
        malf_by_code_summary[mc] = {
            "n": len(sub_m),
            "any_harm_L2_L4_n": any_n,
            "any_harm_L2_L4_pct": any_pct,
            "any_harm_L2_L4_ci": [any_lo, any_hi],
            "major_harm_L3_L4_n": maj_n,
            "major_harm_L3_L4_pct": maj_pct,
            "major_harm_L3_L4_ci": [maj_lo, maj_hi],
        }

    def _pop_malf(cname):
        ev = {x["term"]: int(x["count"]) for x in agg["cohorts"][cname]["event_type"]}
        return ev.get("Malfunction", 0)

    pop_malf = {
        "FTR": _pop_malf("FTR_Silicone"),
        "FWM": _pop_malf("FWM_Saline"),
        "LCJ": _pop_malf("LCJ_Expander"),
        "OXF": _pop_malf("OXF_ADM"),
        "FTM": _pop_malf("FTM_BreastMesh"),
        "NAY": _pop_malf("NAY_RoboticBreast"),
    }
    sample_n_by_code = Counter(malf_codes)
    w_den = w_any = w_major = 0.0
    for code, lvl in zip(malf_codes, malf_cons):
        n_s = sample_n_by_code[code]
        n_p = pop_malf.get(code, 0)
        if n_s <= 0 or n_p <= 0:
            continue
        w = n_p / n_s
        w_den += w
        if lvl >= 2:
            w_any += w
        if lvl >= 3:
            w_major += w
    weighted_any_pct = round(w_any / w_den * 100, 1) if w_den else None
    weighted_major_pct = round(w_major / w_den * 100, 1) if w_den else None

    adjudication_summary = {
        "total_adjudicated_cases": len(adj_rows),
        "arm_a_all_6code_deaths": {
            "n": len(deaths_all),
            "pipeline_a_vs_b_kappa": cohen_kappa_weighted(d_pa, d_pb, "unweighted"),
            "fda_imdrf_vs_consensus_kappa": cohen_kappa_weighted(d_fda, d_cons, "unweighted"),
            "indication_pipeline_a_vs_b_kappa": cohen_kappa_weighted(d_ind_a, d_ind_b, "unweighted"),
            "consensus_counts": dict(d_cons_c),
            "consensus_pct": {k: round(v / len(deaths_all) * 100, 1) for k, v in d_cons_c.items()},
            "implant_214_subset": {
                "n": len(d214_cons),
                "pipeline_a_vs_b_kappa": cohen_kappa_weighted(d214_pa, d214_pb, "unweighted"),
                "fda_imdrf_vs_consensus_kappa": cohen_kappa_weighted(d214_fda, d214_cons, "unweighted"),
                "consensus_counts": dict(d214_cons_c),
                "consensus_pct": {k: round(v / max(len(d214_cons), 1) * 100, 1) for k, v in d214_cons_c.items()},
            },
            "alcl_deaths_inside_census_n": sum(1 for r in deaths_all if re.search(r"\balcl\b|anaplastic large cell", strip_negated_malignancy(full_text_of(r)), re.I)),
        },
        "arm_b_nonfatal_malfunction_200": {
            "n": len(arm_b_dedup),
            "pipeline_a_vs_b_kappa_quadratic": cohen_kappa_weighted(nf_pa, nf_pb, "quadratic"),
            "pipeline_a_vs_b_kappa_unweighted": cohen_kappa_weighted(nf_pa, nf_pb, "unweighted"),
            "fda_structured_vs_consensus_kappa_quadratic": cohen_kappa_weighted(nf_fda, nf_cons, "quadratic"),
            "consensus_level_counts": {f"L{k}": int(v) for k, v in sorted(Counter(nf_cons).items())},
            "malfunction_underclassification_audit": {
                "n_fda_malfunctions_audited": malf_n,
                "reached_patient_harm_L2_L4_n": malf_any_harm,
                "reached_patient_harm_L2_L4_pct": clopper_pearson(malf_any_harm, malf_n)[0],
                "reached_patient_harm_L2_L4_ci": list(clopper_pearson(malf_any_harm, malf_n)[1:]),
                "major_surgical_harm_L3_L4_n": malf_major_harm,
                "major_surgical_harm_L3_L4_pct": clopper_pearson(malf_major_harm, malf_n)[0],
                "major_surgical_harm_L3_L4_ci": list(clopper_pearson(malf_major_harm, malf_n)[1:]),
                "by_product_code": malf_by_code_summary,
                "population_malfunction_counts": pop_malf,
                "quota_weighted_any_harm_L2_L4_pct": weighted_any_pct,
                "quota_weighted_major_harm_L3_L4_pct": weighted_major_pct,
                "weighting_note": "Weights are the frozen code-specific malfunction counts divided by the number of audited malfunctions in that code. Within each code the audited reports are an openFDA slice, not a simple random sample.",
            },
            "indication_by_code": {k: dict(v) for k, v in ind_by_code.items()},
        },
    }

    return {
        "empirical_null_calibration": {
            "silicone_vs_saline_all": emp_null_fill_all,
            "silicone_vs_saline_post2020": emp_null_fill_post,
            "textured_vs_smooth_all": emp_null_tex_all,
            "textured_vs_smooth_post2020": emp_null_tex_post,
        },
        "full_corpus_disproportionality": comparisons,
        "multivariable_case_models": multivar,
        "sensitivity_multiverse_textured_alcl": mv_alcl_out,
        "sensitivity_multiverse_silicone_cc": mv_cc_out,
        "weibull_failure_horizons": weibull_out,
        "adm_mesh_submodule": adm_sub,
        "robotic_mastectomy_nay_submodule": nay_sub,
        "dual_taxonomy_adjudication": adjudication_summary,
    }


# ==============================================================================
# MODULE 3: POST-2003 PMA/510(k) RECALL SURVIVAL & TRI-NATIONAL REGULATORY LAG
# ==============================================================================
def km_curve(times: np.ndarray, events: np.ndarray, landmarks_yr=(3.0, 5.0, 10.0)):
    """Exact Kaplan-Meier failure (1 - S(t)) with Greenwood 95% CI at landmarks."""
    order = np.argsort(times)
    t = times[order]
    e = events[order]
    uniq_t = np.unique(t[e == 1])
    surv = 1.0
    var_sum = 0.0
    pts = [(0.0, 1.0, 0.0)]
    for ut in uniq_t:
        at_risk = float(np.sum(t >= ut))
        d = float(np.sum((t == ut) & (e == 1)))
        if at_risk > 0:
            surv *= (1.0 - d / at_risk)
            if at_risk > d:
                var_sum += d / (at_risk * (at_risk - d))
            pts.append((float(ut), float(surv), float(surv * math.sqrt(var_sum))))
    out = {
        "n": int(len(times)),
        "events": int(np.sum(events)),
        "event_pct": round(float(np.mean(events) * 100), 1),
        "t_max_yr": round(float(np.max(times)), 4) if len(times) else 0.0,
        "curve": [{"t_yr": round(pt_t, 4), "surv": round(pt_s, 6), "cif_pct": round((1.0 - pt_s) * 100.0, 3)} for pt_t, pt_s, _pt_se in pts],
        "landmarks": {},
    }
    for lm in landmarks_yr:
        # Step value at <= lm
        s_val, se_val = 1.0, 0.0
        for pt_t, pt_s, pt_se in pts:
            if pt_t <= lm:
                s_val, se_val = pt_s, pt_se
            else:
                break
        cif = (1.0 - s_val) * 100.0
        n_risk = int(np.sum(t >= lm))
        events_by_lm = int(np.sum((t <= lm) & (e == 1)))
        if events_by_lm == 0:
            # Greenwood variance is zero before the first event and must not be printed as a 0–0 interval.
            upper = (1.0 - (0.05 ** (1.0 / n_risk))) * 100.0 if n_risk > 0 else None
            out["landmarks"][f"yr_{int(lm)}"] = {
                "cif_pct": 0.0,
                "ci_low": 0.0,
                "ci_high": round(upper, 1) if upper is not None else None,
                "n_at_risk": n_risk,
                "ci_method": "zero_event_exact_upper",
            }
        else:
            lo = max(0.0, (1.0 - min(1.0, s_val + 1.959964 * se_val)) * 100.0)
            hi = min(100.0, (1.0 - max(0.0, s_val - 1.959964 * se_val)) * 100.0)
            out["landmarks"][f"yr_{int(lm)}"] = {
                "cif_pct": round(cif, 1),
                "ci_low": round(lo, 1),
                "ci_high": round(hi, 1),
                "n_at_risk": n_risk,
                "ci_method": "greenwood",
            }
    return out


def logrank_test(t1, e1, t0, e0):
    times = np.concatenate([t1, t0])
    events = np.concatenate([e1, e0])
    grp = np.concatenate([np.ones(len(t1)), np.zeros(len(t0))])
    uniq_t = np.unique(times[events == 1])
    O1, E1, V = 0.0, 0.0, 0.0
    for ut in uniq_t:
        n1 = float(np.sum((times >= ut) & (grp == 1)))
        n0 = float(np.sum((times >= ut) & (grp == 0)))
        n = n1 + n0
        d1 = float(np.sum((times == ut) & (events == 1) & (grp == 1)))
        d = float(np.sum((times == ut) & (events == 1)))
        if n > 1 and d > 0:
            O1 += d1
            E1 += d * (n1 / n)
            V += (n1 * n0 * d * (n - d)) / (n * n * (n - 1))
    if V <= 0:
        return {"chi2": 0.0, "p_value": 1.0}
    chi2 = ((O1 - E1) ** 2) / V
    pack = chi2_p_1df(float(chi2))
    return {"chi2": round(float(chi2), 2), "p_value": pack["p_value"], "p_log10": pack["p_log10"]}


def run_module3():
    print("[Module 3] Running Post-2003 PMA/510(k) Recall Survival & Tri-National Regulatory Lag...", flush=True)
    pmas = load_gz(PRIM_DIR / "openfda_breast_device_all_pmas.json.gz")
    k510s = load_gz(PRIM_DIR / "stage1_all_510ks_complete.json.gz")
    rec_core = load_gz(PRIM_DIR / "openfda_breast_device_all_recalls.json.gz")
    rec_ftm = load_gz(PRIM_DIR / "stage1_recalls_ftm_breast.json.gz")
    enf = load_gz(PRIM_DIR / "stage1_enforcement_breast.json.gz")
    hc = json.loads((VAL_DIR / "stage1_health_canada_breast_recalls.json").read_text())
    uk = json.loads((VAL_DIR / "stage1_uk_mhra_breast_alerts.json").read_text())
    tri_ver = json.loads((VAL_DIR / "stage1_tri_national_verification.json").read_text())

    cutoff_dt = datetime(2026, 12, 9)

    # Map FDA enforcement class (Class I/II/III) by event_id (= res_event_number)
    enf_class_by_res = {}
    for e in enf:
        eid = str(e.get("event_id") or "")
        cls = e.get("classification") or ""
        if eid and cls:
            enf_class_by_res[eid] = cls

    # Summarize all 44 core FDA breast-device recalls (16 distinct RES events)
    by_res = defaultdict(list)
    for r in rec_core:
        by_res[str(r.get("res_event_number"))].append(r)

    res_events = []
    pma_first_recall = {}
    k_first_recall = {}
    open_rec_n = 0
    term_durations_days = []
    for res_id, rows in sorted(by_res.items(), key=lambda kv: kv[1][0].get("event_date_initiated") or ""):
        r0 = rows[0]
        dt_i = parse_dt(r0.get("event_date_initiated"))
        dt_t = parse_dt(r0.get("event_date_terminated"))
        st = r0.get("recall_status") or ""
        if "Open" in st:
            open_rec_n += len(rows)
        if dt_i and dt_t and dt_t >= dt_i:
            term_durations_days.append((dt_t - dt_i).days)
        pmas_r = sorted(set(p for x in rows for p in (x.get("pma_numbers") or [])))
        ks_r = sorted(set(k for x in rows for k in (x.get("k_numbers") or [])))
        for p in pmas_r:
            if dt_i and (p not in pma_first_recall or dt_i < pma_first_recall[p]):
                pma_first_recall[p] = dt_i
        for k in ks_r:
            if dt_i and (k not in k_first_recall or dt_i < k_first_recall[k]):
                k_first_recall[k] = dt_i
        res_events.append({
            "res_event_number": res_id,
            "date_initiated": r0.get("event_date_initiated"),
            "date_terminated": r0.get("event_date_terminated"),
            "status": st,
            "fda_class": enf_class_by_res.get(res_id, "Unclassified/Pre-2012"),
            "n_records": len(rows),
            "product_codes": sorted(set(str(x.get("product_code") or "") for x in rows)),
            "firm": normalize_mfr(r0.get("recalling_firm")),
            "root_cause": r0.get("root_cause_description"),
            "product_blob": " ".join((x.get("product_description") or "") for x in rows),
            "reason_blob": " ".join((x.get("reason_for_recall") or "") for x in rows),
            "pma_numbers": pmas_r,
            "k_numbers": ks_r,
        })

    # Post-2003 Strictly Left-Truncation-Free Cohort (decision_date >= 2003-01-01)
    # 1) Unique Original PMAs (FTR/FWM): track all 9 original PMAs & strictly post-2003 original PMAs + ALL post-2003 PMA regulatory actions (n=372? let's count!)
    orig_pmas = [p for p in pmas if not (p.get("supplement_number") or "").strip()]
    pma_actions_ge2003 = [p for p in pmas if (p.get("decision_date") or "") >= "2003-01-01"]
    orig_pmas_ge2003 = [p for p in orig_pmas if (p.get("decision_date") or "") >= "2003-01-01"]

    # 2) Breast-specific 510(k) clearances (LCJ + OXF) strictly >= 2003-01-01
    k_lcj_oxf_all = [k for k in k510s if k.get("product_code") in ("LCJ", "OXF")]
    k_lcj_oxf_ge2003 = [k for k in k_lcj_oxf_all if (k.get("decision_date") or "") >= "2003-01-01"]

    # Build device-level survival rows for strictly post-2003 ORIGINAL authorizations (Original PMAs >=2003 + LCJ/OXF 510(k)s >=2003)
    # AND regulatory-action-level survival (ALL post-2003 PMA actions vs LCJ/OXF 510(k)s)
    def _build_surv(records, id_field, recall_map, pathway_lbl):
        ts, evs = [], []
        for rec in records:
            dd = parse_dt(rec.get("decision_date"))
            if not dd or dd < datetime(2003, 1, 1):
                continue
            did = rec.get(id_field)
            rd = recall_map.get(did)
            if rd and rd >= dd:
                ts.append(max((rd - dd).days / 365.25, 0.01))
                evs.append(1)
            else:
                ts.append(max((cutoff_dt - dd).days / 365.25, 0.01))
                evs.append(0)
        return np.array(ts, dtype=float), np.array(evs, dtype=int)

    t_pma_orig, e_pma_orig = _build_surv(orig_pmas_ge2003, "pma_number", pma_first_recall, "PMA_Orig")
    t_pma_act, e_pma_act = _build_surv(pma_actions_ge2003, "pma_number", pma_first_recall, "PMA_Action")
    t_lcj_03, e_lcj_03 = _build_surv([k for k in k_lcj_oxf_ge2003 if k.get("product_code") == "LCJ"], "k_number", k_first_recall, "LCJ_510k")
    t_oxf_03, e_oxf_03 = _build_surv([k for k in k_lcj_oxf_ge2003 if k.get("product_code") == "OXF"], "k_number", k_first_recall, "OXF_510k")
    t_k510_03 = np.concatenate([t_lcj_03, t_oxf_03])
    e_k510_03 = np.concatenate([e_lcj_03, e_oxf_03])

    # Also build PMA recalls across ALL 9 original PMAs (noting 3 pre-2003 vs 6 post-2003 transparently!)
    orig_pma_summary = []
    for p in sorted(orig_pmas, key=lambda x: x.get("decision_date") or ""):
        pn = p.get("pma_number")
        dd = parse_dt(p.get("decision_date"))
        rd = pma_first_recall.get(pn)
        orig_pma_summary.append({
            "pma_number": pn,
            "product_code": p.get("product_code"),
            "trade_name": p.get("trade_name"),
            "applicant": normalize_mfr(p.get("applicant")),
            "decision_date": p.get("decision_date"),
            "post_2003": bool(dd and dd >= datetime(2003, 1, 1)),
            "recalled": bool(rd is not None),
            "first_recall_date": rd.strftime("%Y-%m-%d") if rd else None,
            "years_to_recall": round((rd - dd).days / 365.25, 2) if (rd and dd and rd >= dd) else None,
        })

    # Tri-National Cross-Border Recall & Safety-Alert Concordance & Lag Table (100% live-verified timestamps!)
    # Inspect UK MHRA 2026-03-31 FSN body to check whether it mentions breast tissue expanders/implants
    uk_2026_hit = [r for r in uk["records"] if (r.get("first_published_at") or "").startswith("2026-03")]
    uk_2026_excerpt = uk_2026_hit[0].get("body_excerpt", "")[:400] if uk_2026_hit else ""

    tri_events = [
        {
            "event_group": "Allergan BIOCELL Textured Implants (Global Withdrawal)",
            "device_class": "FTR/FWM Textured",
            "us_fda_date": "2019-07-24",
            "us_fda_action": "Class I Recall (RES 83500; 15 records; still Open)",
            "hc_date": "2019-05-28",
            "hc_action": "Licence Suspension (Notice of Intent 2019-04-04; Type II recalls 2019-05-30/06-07)",
            "uk_mhra_date": "2018-12-19",
            "uk_mhra_action": "MHRA Statement on EU/CE Suspension (FSN digest 2019-08-12)",
            "fda_minus_hc_days": (datetime(2019, 7, 24) - datetime(2019, 5, 28)).days,
            "fda_minus_uk_days": (datetime(2019, 7, 24) - datetime(2018, 12, 19)).days,
            "hc_minus_uk_days": (datetime(2019, 5, 28) - datetime(2018, 12, 19)).days,
            "jurisdictions_present": "US + Canada + UK (3/3)",
        },
        {
            "event_group": "Allergan Natrelle 133 Textured Tissue Expanders",
            "device_class": "LCJ Expander",
            "us_fda_date": "2019-07-24",
            "us_fda_action": "Class I Recall (RES 83500)",
            "hc_date": "2019-07-29",
            "hc_action": "Type II Recall (Natrelle 133 Tissue Expander)",
            "uk_mhra_date": "2019-08-12",
            "uk_mhra_action": "Field Safety Notice Digest (5-9 Aug 2019)",
            "fda_minus_hc_days": (datetime(2019, 7, 24) - datetime(2019, 7, 29)).days,
            "fda_minus_uk_days": (datetime(2019, 7, 24) - datetime(2019, 8, 12)).days,
            "hc_minus_uk_days": (datetime(2019, 7, 29) - datetime(2019, 8, 12)).days,
            "jurisdictions_present": "US + Canada + UK (3/3)",
        },
        {
            "event_group": "Ideal Implant Structured Saline Breast Implant",
            "device_class": "FWM Saline",
            "us_fda_date": "2019-03-18",
            "us_fda_action": "Class II Recall (RES 83251; process control)",
            "hc_date": "2019-03-13",
            "hc_action": "Type II Recall (Ideal Implant Structured)",
            "uk_mhra_date": None,
            "uk_mhra_action": "Not marketed / No MHRA alert",
            "fda_minus_hc_days": (datetime(2019, 3, 18) - datetime(2019, 3, 13)).days,
            "fda_minus_uk_days": None,
            "hc_minus_uk_days": None,
            "jurisdictions_present": "US + Canada (2/3)",
        },
        {
            "event_group": "Mentor Saline Breast Implants (Shell Weakness)",
            "device_class": "FWM Saline",
            "us_fda_date": "2021-09-30",
            "us_fda_action": "Class II Recall (RES 88868; still Open)",
            "hc_date": "2022-03-10",
            "hc_action": "Type II Recall (Mentor Saline Breast Implants)",
            "uk_mhra_date": None,
            "uk_mhra_action": "Unmatched in public MHRA alerts",
            "fda_minus_hc_days": (datetime(2021, 9, 30) - datetime(2022, 3, 10)).days,
            "fda_minus_uk_days": None,
            "hc_minus_uk_days": None,
            "jurisdictions_present": "US + Canada (2/3)",
        },
        {
            "event_group": "Allergan 2D Barcode Labeling Recall (Natrelle)",
            "device_class": "FTR/FWM",
            "us_fda_date": "2019-11-06",
            "us_fda_action": "Class III Recall (RES 84318; 3 records)",
            "hc_date": None,
            "hc_action": "Unmatched in Health Canada portal",
            "uk_mhra_date": None,
            "uk_mhra_action": "Unmatched in MHRA alerts",
            "fda_minus_hc_days": None,
            "fda_minus_uk_days": None,
            "hc_minus_uk_days": None,
            "jurisdictions_present": "US Only (1/3)",
        },
        {
            "event_group": "B. Braun & Mentor Tissue Expander Blunt Needle Recalls (2026)",
            "device_class": "LCJ Expander",
            "us_fda_date": "2026-02-02",
            "us_fda_action": "Class II Recalls (RES 98380 2026-02-02; RES 98482 2026-02-18; 10 records)",
            "hc_date": None,
            "hc_action": "Unmatched as of Dec 2026",
            "uk_mhra_date": "2026-03-31" if "expander" in uk_2026_excerpt.lower() or "mentor" in uk_2026_excerpt.lower() or "braun" in uk_2026_excerpt.lower() else None,
            "uk_mhra_action": "MHRA FSN Digest (23-27 Mar 2026)" if ("expander" in uk_2026_excerpt.lower() or "mentor" in uk_2026_excerpt.lower() or "braun" in uk_2026_excerpt.lower()) else "Unmatched as of Dec 2026",
            "fda_minus_hc_days": None,
            "fda_minus_uk_days": (datetime(2026, 2, 18) - datetime(2026, 3, 31)).days if ("expander" in uk_2026_excerpt.lower() or "mentor" in uk_2026_excerpt.lower() or "braun" in uk_2026_excerpt.lower()) else None,
            "hc_minus_uk_days": None,
            "jurisdictions_present": "US + UK (2/3)" if ("expander" in uk_2026_excerpt.lower() or "mentor" in uk_2026_excerpt.lower() or "braun" in uk_2026_excerpt.lower()) else "US Only (1/3)",
        },
        {
            "event_group": "BIA-ALCL National Reporting & Clinical Safety Alerts",
            "device_class": "All Implants",
            "us_fda_date": "2019-02-06",
            "us_fda_action": "FDA Letter to HCPs (Boxed Warning 2021-10-27)",
            "hc_date": "2019-02-12",
            "hc_action": "Health Canada Updated Safety Review (follow-up 2022-04-06)",
            "uk_mhra_date": "2018-07-26",
            "uk_mhra_action": "MHRA MDA/2018/027 (guidance 2017-07-26 & 2021-11-01)",
            "fda_minus_hc_days": (datetime(2019, 2, 6) - datetime(2019, 2, 12)).days,
            "fda_minus_uk_days": (datetime(2019, 2, 6) - datetime(2018, 7, 26)).days,
            "hc_minus_uk_days": (datetime(2019, 2, 12) - datetime(2018, 7, 26)).days,
            "jurisdictions_present": "US + Canada + UK (3/3)",
        },
        {
            "event_group": "BIA-SCC & Capsule-Associated Malignancy Safety Alerts",
            "device_class": "All Implants",
            "us_fda_date": "2022-09-08",
            "us_fda_action": "FDA Safety Communication (updated 2023-03-08)",
            "hc_date": None,
            "hc_action": "No standalone BIA-SCC recall record in portal",
            "uk_mhra_date": "2023-08-07",
            "uk_mhra_action": "MHRA Guidance on Capsule-Associated SCC & Lymphomas",
            "fda_minus_hc_days": None,
            "fda_minus_uk_days": (datetime(2022, 9, 8) - datetime(2023, 8, 7)).days,
            "hc_minus_uk_days": None,
            "jurisdictions_present": "US + UK (2/3)",
        },
        {
            "event_group": "Silimed CE-Certificate Suspension (Surface Contamination)",
            "device_class": "FTR Non-US",
            "us_fda_date": None,
            "us_fda_action": "Not FDA-approved in US",
            "hc_date": None,
            "hc_action": "No Health Canada portal recall",
            "uk_mhra_date": "2015-09-23",
            "uk_mhra_action": "MHRA Press Release & MDA (2015-09-25)",
            "fda_minus_hc_days": None,
            "fda_minus_uk_days": None,
            "hc_minus_uk_days": None,
            "jurisdictions_present": "UK/EU Only (1/3)",
        },
        {
            "event_group": "Poly Implant Prothese (PIP) Unapproved Industrial Silicone",
            "device_class": "FTR Non-US",
            "us_fda_date": None,
            "us_fda_action": "Never FDA-approved in US",
            "hc_date": None,
            "hc_action": "Never licensed in Canada",
            "uk_mhra_date": "2014-12-17",
            "uk_mhra_action": "MHRA Archived MDAs & Toxicology Testing (orig. 2010-2012)",
            "fda_minus_hc_days": None,
            "fda_minus_uk_days": None,
            "hc_minus_uk_days": None,
            "jurisdictions_present": "UK/EU Only (1/3)",
        },
    ]
    pd.DataFrame(tri_events).to_csv(RES_DIR / "tri_national_recall_lag.csv", index=False)

    # Cross-border lag. Safety communications and licence suspensions stay in the timeline table.
    # The summary lag uses one Canadian product recall (Type I/II/III) per US RES event.
    fda_2015_2026_events = [e for e in res_events if (e["date_initiated"] or "") >= "2015-01-01"]
    legacy_signed = [e["fda_minus_hc_days"] for e in tri_events if e["fda_minus_hc_days"] is not None and "Recall" in (e["us_fda_action"] or "")]
    legacy_recall_only = []
    for e in tri_events:
        if e["fda_minus_hc_days"] is None or "Recall" not in (e["us_fda_action"] or ""):
            continue
        hc_act = (e.get("hc_action") or "").lower()
        if "type ii" in hc_act or "type i" in hc_act or "recall" in hc_act:
            if "suspension" in hc_act and "type" not in hc_act:
                continue
            legacy_recall_only.append(e["fda_minus_hc_days"])

    def _score_hc_to_res(title: str, ev: dict) -> int:
        blob = f"{ev.get('product_blob') or ''} {ev.get('reason_blob') or ''} {ev.get('firm') or ''}".lower()
        codes = " ".join(ev.get("product_codes") or [])
        score = 0
        if "ideal" in title and "ideal" in blob:
            score += 6
        if "mentor" in title and "saline" in title and "mentor" in blob and ("saline" in blob or "FWM" in codes):
            score += 6
        if ("biocell" in title or "style 168" in title or "410" in title) and ("biocell" in blob or "textured" in blob) and "allergan" in blob:
            score += 5
        if "133" in title and "expander" in title and ("133" in blob or "expander" in blob) and "allergan" in blob:
            score += 6
        return score

    product_pairs = []
    for hc_rec in hc.get("records") or []:
        rtype = (hc_rec.get("recall_type") or "").strip().lower()
        if not rtype.startswith("type"):
            continue
        title = html.unescape(hc_rec.get("title") or "").lower()
        hc_dt = parse_dt(hc_rec.get("date"))
        best = None
        for ev in res_events:
            score = _score_hc_to_res(title, ev)
            if score <= 0:
                continue
            fda_dt = parse_dt(ev.get("date_initiated"))
            if not fda_dt or not hc_dt:
                continue
            lag = (fda_dt - hc_dt).days
            if abs(lag) > 800:
                continue
            cand = (score, abs(lag), lag, ev, hc_rec)
            if best is None or cand[0] > best[0] or (cand[0] == best[0] and cand[1] < best[1]):
                best = cand
        if best is None:
            continue
        score, _, lag, ev, src = best
        product_pairs.append({
            "res_event_number": ev["res_event_number"],
            "fda_date": ev["date_initiated"],
            "hc_date": src.get("date"),
            "hc_title": html.unescape(src.get("title") or "")[:180],
            "hc_recall_type": src.get("recall_type"),
            "fda_minus_hc_days": lag,
            "match_score": score,
        })

    # One US RES contributes once. Keep the earliest Canadian product-recall date for that RES.
    by_res_pairs = {}
    for pair in product_pairs:
        rid = pair["res_event_number"]
        prev = by_res_pairs.get(rid)
        if prev is None or (pair["hc_date"] or "") < (prev["hc_date"] or ""):
            by_res_pairs[rid] = pair
    dedup_pairs = sorted(by_res_pairs.values(), key=lambda x: x["fda_date"] or "")
    dedup_lags = [p["fda_minus_hc_days"] for p in dedup_pairs]
    matched_res_ids = {p["res_event_number"] for p in dedup_pairs}
    fda_ev_matched_hc = len(matched_res_ids)
    fda_ev_unmatched_hc = len(fda_2015_2026_events) - fda_ev_matched_hc

    decision_codes = Counter((p.get("decision_code") or "") for p in pmas)
    withdrawal_n = sum(1 for p in pmas if "withdraw" in f"{p.get('supplement_reason') or ''} {p.get('supplement_type') or ''}".lower())
    k_withdrawal_n = sum(1 for k in k510s if "withdraw" in f"{k.get('statement_or_summary') or ''} {k.get('clearance_type') or ''}".lower())

    return {
        "premarket_counts": {
            "pmas_total_all_years": len(pmas),
            "pmas_original_all_years": len(orig_pmas),
            "pmas_original_ge2003": len(orig_pmas_ge2003),
            "pmas_actions_ge2003": len(pma_actions_ge2003),
            "k510_lcj_all": sum(1 for k in k510s if k.get("product_code") == "LCJ"),
            "k510_oxf_all": sum(1 for k in k510s if k.get("product_code") == "OXF"),
            "k510_lcj_oxf_all": len(k_lcj_oxf_all),
            "k510_lcj_ge2003": len(t_lcj_03),
            "k510_oxf_ge2003": len(t_oxf_03),
            "k510_lcj_oxf_ge2003": len(k_lcj_oxf_ge2003),
            "k510_ftm_all": sum(1 for k in k510s if k.get("product_code") == "FTM"),
            "k510_nay_all": sum(1 for k in k510s if k.get("product_code") == "NAY"),
        },
        "fda_recalls_summary": {
            "core_recall_records_n": len(rec_core),
            "core_distinct_res_events_n": len(res_events),
            "ftm_breast_recall_records_n": len(rec_ftm),
            "enforcement_records_n": len(enf),
            "open_recall_records_n": open_rec_n,
            "open_recall_records_pct": round(open_rec_n / len(rec_core) * 100, 1),
            "terminated_recall_records_n": len(rec_core) - open_rec_n,
            "median_termination_days": round(float(np.median(term_durations_days)), 1) if term_durations_days else None,
            "iqr_termination_days": [round(float(np.percentile(term_durations_days, 25)), 1), round(float(np.percentile(term_durations_days, 75)), 1)] if term_durations_days else None,
            "by_product_code": dict(Counter(r.get("product_code") for r in rec_core)),
            "by_fda_class_records": dict(Counter(enf_class_by_res.get(str(r.get("res_event_number")), "Pre-2012/Unclassified") for r in rec_core)),
            "distinct_events": res_events,
        },
        "original_pmas_audit": orig_pma_summary,
        "post2003_recall_survival": {
            "primary_unit": "original_authorization",
            "primary_estimand": "time_from_original_approval_or_clearance_to_first_recall",
            "action_level_model": "pseudoreplicated_sensitivity_not_primary",
            "competing_exit": {
                "aalen_johansen_fitted": False,
                "pma_decision_codes": dict(decision_codes),
                "pma_withdrawal_records_n": withdrawal_n,
                "k510_withdrawal_text_n": k_withdrawal_n,
                "reason": "The PMA and 510(k) extracts record approvals and clearances. They do not contain a dated non-recall market exit, so a competing-exit model is not identified.",
            },
            "pma_original_ge2003": km_curve(t_pma_orig, e_pma_orig),
            "pma_all_actions_ge2003": km_curve(t_pma_act, e_pma_act),
            "k510_lcj_oxf_ge2003": km_curve(t_k510_03, e_k510_03),
            "k510_lcj_only_ge2003": km_curve(t_lcj_03, e_lcj_03),
            "k510_oxf_only_ge2003": km_curve(t_oxf_03, e_oxf_03),
            "logrank_primary_original_pma_vs_k510": logrank_test(t_pma_orig, e_pma_orig, t_k510_03, e_k510_03),
            "logrank_pma_orig_vs_k510_lcj_oxf": logrank_test(t_pma_orig, e_pma_orig, t_k510_03, e_k510_03),
            "logrank_pseudoreplicated_actions_vs_k510": logrank_test(t_pma_act, e_pma_act, t_k510_03, e_k510_03),
            "logrank_pma_actions_vs_k510_lcj_oxf": logrank_test(t_pma_act, e_pma_act, t_k510_03, e_k510_03),
        },
        "tri_national_audit": {
            "us_fda_core_recalls_n": len(rec_core),
            "us_fda_distinct_events_n": len(res_events),
            "us_fda_2015_2026_distinct_events_n": len(fda_2015_2026_events),
            "health_canada_confirmed_alerts_n": hc["confirmed_breast_device_records_n"],
            "uk_mhra_confirmed_alerts_n": uk["confirmed_mhra_breast_items_n"],
            "australia_tga_verification": tri_ver["australia_tga_hub"],
            "biocell_timeline_lags_days": {
                "uk_mhra_to_us_fda": (datetime(2019, 7, 24) - datetime(2018, 12, 19)).days,
                "hc_notice_to_us_fda": (datetime(2019, 7, 24) - datetime(2019, 4, 4)).days,
                "hc_suspension_to_us_fda": (datetime(2019, 7, 24) - datetime(2019, 5, 28)).days,
                "us_fda_to_hc_natrelle133": (datetime(2019, 7, 29) - datetime(2019, 7, 24)).days,
                "us_fda_to_uk_fsn_digest": (datetime(2019, 8, 12) - datetime(2019, 7, 24)).days,
            },
            "cross_border_matched_product_recall_lags": {
                "rule": "one_pair_per_us_res_using_earliest_canadian_type_recall",
                "product_recall_pairs_before_res_dedup": product_pairs,
                "res_deduplicated_pairs": dedup_pairs,
                "fda_vs_hc_n_matched_pairs": len(dedup_pairs),
                "fda_minus_hc_signed_days_list": dedup_lags,
                "fda_minus_hc_median_abs_lag_days": round(float(np.median(np.abs(dedup_lags))), 1) if dedup_lags else None,
                "legacy_pairs_mixing_suspension_signed_days": legacy_signed,
                "legacy_median_abs_lag_days": round(float(np.median(np.abs(legacy_signed))), 1) if legacy_signed else None,
                "legacy_recall_vs_recall_without_res_dedup_signed_days": legacy_recall_only,
                "legacy_recall_vs_recall_without_res_dedup_median_abs_days": round(float(np.median(np.abs(legacy_recall_only))), 1) if legacy_recall_only else None,
                "fda_2015_2026_events_matched_in_hc_n": fda_ev_matched_hc,
                "fda_2015_2026_events_unmatched_in_hc_pct": round(fda_ev_unmatched_hc / len(fda_2015_2026_events) * 100, 1) if fda_2015_2026_events else None,
            },
            "uk_2026_fsn_excerpt": uk_2026_excerpt,
            "events_table": tri_events,
        },
    }


def export_summary_tables(master: dict):
    """Export clean machine-readable CSV tables to _WORK/05_tables/."""
    # Table 1 CSV: 6 breast device codes + ASR transition
    t1_rows = []
    m1 = master["module1_asr_and_landscape"]
    labels = [
        ("FTR_Silicone", "Silicone Gel Breast Implants (FTR)"),
        ("FWM_Saline", "Saline-Filled Breast Implants (FWM)"),
        ("LCJ_Expander", "Breast Tissue Expanders (LCJ)"),
        ("OXF_ADM", "Breast ADM / Absorbable Mesh (OXF)"),
        ("FTM_BreastMesh", "Breast-Filtered Surgical Mesh (FTM)"),
        ("NAY_RoboticBreast", "Robotic Breast / Mastectomy (NAY)"),
    ]
    for key, lbl in labels:
        c = m1["cohorts"][key]
        f = m1["asr_fold_changes"][key]
        t1_rows.append({
            "Device_Class": lbl,
            "Total_MDRs": c["total"],
            "Deaths": c["deaths"],
            "Injuries_pct": c["injury_pct"],
            "Malfunctions_pct": c["malfunction_pct"],
            "Manufacturer_Reports_pct": c["mfr_report_pct"],
            "PreASR_Mean_2010_2016": f["mean_2010_2016"],
            "Year_2019_Sunset": f["y2019_sunset"],
            "PostASR_2020_2026_N": c["post_2020_2026_total"],
            "PostASR_Share_pct": c["post_2020_2026_share_pct"],
            "Fold_2019_vs_PreASR": f["fold_2019_vs_2010_2016"],
        })
    pd.DataFrame(t1_rows).to_csv(TAB_DIR / "table1_cohort_asr.csv", index=False)

    # Table 2 CSV: Risk architecture (Textured vs Smooth & Silicone vs Saline)
    t2_rows = []
    m2 = master["module2_risk_and_adjudication"]
    for grp_lbl, grp_key in [
        ("Textured vs Smooth (All Years)", "textured_vs_smooth_all"),
        ("Textured vs Smooth (Post-ASR 2020-2026)", "textured_vs_smooth_post2020"),
        ("Silicone vs Saline (All Years)", "silicone_vs_saline_all"),
        ("Silicone vs Saline (Post-ASR 2020-2026)", "silicone_vs_saline_post2020"),
    ]:
        for ep in ("bia_alcl", "bia_scc", "death", "seroma", "capsular_contracture", "rupture_deflation", "infection", "necrosis_dehiscence", "bii_systemic"):
            if ep in m2["full_corpus_disproportionality"][grp_key]:
                v = m2["full_corpus_disproportionality"][grp_key][ep]
                t2_rows.append({"Comparison": grp_lbl, "Endpoint": ep, **v})
    pd.DataFrame(t2_rows).to_csv(TAB_DIR / "table2_risk_architecture.csv", index=False)

    # Table 3 CSV: Tri-national regulatory lag
    pd.DataFrame(master["module3_regulatory_and_lag"]["tri_national_audit"]["events_table"]).to_csv(TAB_DIR / "table3_regulatory_lag.csv", index=False)


def assert_negation_guard():
    rec = {
        "texts": [["Narrative", "ALCL was ruled out. No patient involvement."]],
        "patient_problems": [],
        "product_problems": [],
        "devices": [{"code": "FTR", "brand": "Smooth", "mfr": "MENTOR"}],
        "event_type": "Malfunction",
        "date_received": "20200101",
    }
    tier_a, _ = adjudicate_death_pipeline_a(rec)
    tier_b, _ = adjudicate_death_pipeline_b(rec)
    lvl_a, _ = adjudicate_nonfatal_pipeline_a(rec)
    lvl_b, _ = adjudicate_nonfatal_pipeline_b(rec)
    if tier_a == "Device_Related" or tier_b == "Device_Related" or lvl_a == 4 or lvl_b == 4:
        raise RuntimeError(f"Negation guard failed A={tier_a}/L{lvl_a} B={tier_b}/L{lvl_b}")


def main():
    assert_negation_guard()
    agg = json.loads((PRIM_DIR / "stage1_maude_aggregations.json").read_text())
    # Load all case-level pools (combining initial verified censuses/samples + Stage-1 multi-era slices)
    case_pools = {
        "ftr": load_gz(PRIM_DIR / "openfda_breast_ftr_sample1000.json.gz") + load_gz(PRIM_DIR / "stage1_ftr_multiera.json.gz"),
        "fwm": load_gz(PRIM_DIR / "openfda_breast_fwm_sample1000.json.gz") + load_gz(PRIM_DIR / "stage1_fwm_multiera.json.gz"),
        "lcj": load_gz(PRIM_DIR / "openfda_breast_lcj_sample1000.json.gz"),
        "oxf": load_gz(PRIM_DIR / "openfda_breast_oxf_all_mdrs.json.gz"),
        "ftm": load_gz(PRIM_DIR / "stage1_ftm_breast_all.json.gz"),
        "nay_broad_167": load_gz(PRIM_DIR / "openfda_breast_nay_all_mdrs.json.gz"),
        "nay_strict_141": load_gz(PRIM_DIR / "stage1_nay_breast_strict_all.json.gz"),
        "nay_nonbreast": load_gz(PRIM_DIR / "stage1_nay_nonbreast_sample.json.gz"),
        "deaths_6": load_gz(PRIM_DIR / "stage1_all_deaths_6codes.json.gz"),
        "alcl": load_gz(PRIM_DIR / "stage1_bia_alcl_stratified.json.gz"),
        "malfunctions": load_gz(PRIM_DIR / "stage1_implant_malfunctions.json.gz"),
        "textured": load_gz(PRIM_DIR / "stage1_textured_stratified.json.gz"),
        "smooth": load_gz(PRIM_DIR / "stage1_smooth_stratified.json.gz"),
    }

    m1 = run_module1(agg, case_pools)
    m2 = run_module2(agg, case_pools)
    m3 = run_module3()

    master = {
        "study": "Study — Multi-Regulatory Breast Reconstruction & Robotic Mastectomy Device Safety Audit",
        "generated_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "module1_asr_and_landscape": m1,
        "module2_risk_and_adjudication": m2,
        "module3_regulatory_and_lag": m3,
    }
    (RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    export_summary_tables(master)

    # Print comprehensive verification summary
    print("\n" + "=" * 72)
    print(f"FROZEN MASTER RESULTS SUMMARY (openFDA {m1['openfda_last_updated']})")
    print("=" * 72)
    print(f"Total 6-Code Breast MDRs: {m1['total_6codes_mdrs']:,}")
    print("ASR Fold-Changes (2019 vs 2010-2016 mean):", {k: v["fold_2019_vs_2010_2016"] for k, v in m1["asr_fold_changes"].items()})
    print("Reporting Lag (median days, >1yr%):")
    for ek, ev in m1["reporting_lag_forensics"].items():
        print(f"  {ek:22s}: med={ev['median_days']}d (IQR {ev['iqr_low_days']}-{ev['iqr_high_days']}), >1yr={ev['pct_gt_1yr']}%, >3yr={ev['pct_gt_3yr']}% (n={ev['n_valid_lag']})")
    print(f"  Lag 2017-2018 vs Pre-ASR P = {m1['reporting_lag_2017_2018_vs_pre_p']:.3e} | vs Post-2022 P = {m1['reporting_lag_2017_2018_vs_post2022_p']:.3e}")

    print("\nPost-ASR Steady-State ITS (2020Q1-2026Q3, break=2021Q4 Boxed Warning):")
    for c in ("FTR_Silicone", "FWM_Saline", "BIA_ALCL", "Textured_All", "Smooth_All", "NAY_RoboticBreast"):
        tm = m1["its_models"]["post_asr_2020_2026Q3"][c]["terms"]
        def _ps(p):
            return "NA" if p is None else f"{p:.3g}"
        print(f"  {c:18s}: pre-slope={tm['time']['coef']:+.1f}/q (P={_ps(tm['time']['p_value'])}) | step21Q4={tm['step1']['coef']:+.1f} (P={_ps(tm['step1']['p_value'])}) | dSlope={tm['slope1']['coef']:+.1f}/q (P={_ps(tm['slope1']['p_value'])})")

    print("\nKey Disproportionality (All-Years & Post-ASR 2020-2026):")
    for k in ("textured_vs_smooth_all", "textured_vs_smooth_post2020", "silicone_vs_saline_all", "silicone_vs_saline_post2020"):
        print(f"  [{k}]")
        for ep in ("bia_alcl", "bia_scc", "death", "seroma", "capsular_contracture", "rupture_deflation"):
            v = m2["full_corpus_disproportionality"][k].get(ep)
            if v:
                pcal = v.get("p_calibrated")
                pcal_s = "underflow" if pcal is None else f"{pcal:.3e}"
                plog = v.get("p_calibrated_log10")
                print(f"    {ep:22s}: {v['pct1']:5.2f}% vs {v['pct0']:5.2f}% | OR={v['or']:.2f} ({v['ci_low']:.2f}-{v['ci_high']:.2f}) | E-val={v['e_value_point']:.2f}/{v['e_value_ci']:.2f} (sqrt={v['common_outcome_sqrt_rule']}) | p_cal={pcal_s} log10={plog}")

    print("\nMultivariable Case-Level aORs:")
    for k in ("textured_vs_smooth_bia_alcl", "textured_vs_smooth_seroma", "textured_vs_smooth_cc", "silicone_vs_saline_cc", "silicone_vs_saline_rupture"):
        v = m2["multivariable_case_models"].get(k)
        if v and v.get("terms") and v.get("primary_term") in v["terms"]:
            pt = v["primary_term"]
            t = v["terms"][pt]
            pv = t["p_value"]
            pv_s = "underflow" if pv is None else f"{pv:.3e}"
            print(f"  {k:28s} (n={v['n']}, ev={v['events']}): aOR={t['aOR']:.2f} ({t['ci_low']:.2f}-{t['ci_high']:.2f}), P={pv_s}, E-val={t['e_value_point']}/{t['e_value_ci']} (sqrt={t['common_outcome_sqrt_rule']})")

    print("\nWeibull Failure Horizons:")
    for k, v in m2["weibull_failure_horizons"].items():
        print(f"  {k:26s}: n={v['n_valid']:4d} | med={v['median_yr']}y (IQR {v['iqr_low_yr']}-{v['iqr_high_yr']}) | beta={v['weibull_shape_beta']} | eta={v['weibull_scale_eta_yr']}y | {v['failure_regime']}")

    adj = m2["dual_taxonomy_adjudication"]
    print("\nDual-Taxonomy Computational Adjudication (n=%d):" % adj["total_adjudicated_cases"])
    da = adj["arm_a_all_6code_deaths"]
    print(f"  Arm A ALL 6-Code Deaths (n={da['n']}): Pipeline A vs B kappa={da['pipeline_a_vs_b_kappa']} | FDA IMDRF vs Cons kappa={da['fda_imdrf_vs_consensus_kappa']} | Cons={da['consensus_pct']} | ALCL={da['alcl_deaths_inside_census_n']}")
    print(f"    Implant 214 subset: kappa={da['implant_214_subset']['pipeline_a_vs_b_kappa']} | Cons={da['implant_214_subset']['consensus_pct']}")
    db = adj["arm_b_nonfatal_malfunction_200"]
    mu = db["malfunction_underclassification_audit"]
    print(f"  Arm B Non-Fatal/Malf (n={db['n']}): A vs B kw={db['pipeline_a_vs_b_kappa_quadratic']} | FDA vs Cons kw={db['fda_structured_vs_consensus_kappa_quadratic']}")
    print(f"    Malfunction under-classification (n={mu['n_fda_malfunctions_audited']}): Any harm L2-L4={mu['reached_patient_harm_L2_L4_pct']}% ({mu['reached_patient_harm_L2_L4_n']}/{mu['n_fda_malfunctions_audited']}), Major surgical L3-L4={mu['major_surgical_harm_L3_L4_pct']}% ({mu['major_surgical_harm_L3_L4_n']}/{mu['n_fda_malfunctions_audited']})")

    print("\nNAY Robotic Breast Submodule:")
    ns = m2["robotic_mastectomy_nay_submodule"]
    print(f"  Broad={ns['broad_step0_n']} -> Strict={ns['strict_breast_mastectomy_n']} (excluded {ns['non_breast_port_excluded_from_broad_n']} [{ns['non_breast_port_excluded_pct']}%] non-breast port-site; confirmed RNSM={ns['confirmed_primary_breast_proc_n']})")
    print(f"  Strict vs All-NAY Injury OR={ns['strict_vs_all_nay_injury_or']['or']} ({ns['strict_vs_all_nay_injury_or']['ci_low']}-{ns['strict_vs_all_nay_injury_or']['ci_high']})")
    print(f"  Strict profile: nec={ns['strict_profile']['necrosis']}, inf={ns['strict_profile']['infection']}, ser={ns['strict_profile']['seroma']}, therm={ns['strict_profile']['thermal']}, conv={ns['strict_profile']['conv_open']}")
    print(f"  Confirmed RNSM profile: nec={ns['confirmed_rnsm_profile']['necrosis']}, inf={ns['confirmed_rnsm_profile']['infection']}, ser={ns['confirmed_rnsm_profile']['seroma']}, therm={ns['confirmed_rnsm_profile']['thermal']}, conv={ns['confirmed_rnsm_profile']['conv_open']}")

    print("\nModule 3 Post-2003 Survival & Tri-National Lag:")
    s3 = m3["post2003_recall_survival"]
    print("  PMA Orig >=2003:", s3["pma_original_ge2003"])
    print("  PMA Actions >=2003:", s3["pma_all_actions_ge2003"])
    print("  510(k) LCJ+OXF >=2003:", s3["k510_lcj_oxf_ge2003"])
    print("  Log-rank (PMA orig vs 510k):", s3["logrank_pma_orig_vs_k510_lcj_oxf"])
    print("  Log-rank (PMA actions vs 510k):", s3["logrank_pma_actions_vs_k510_lcj_oxf"])
    print("  BIOCELL lags:", m3["tri_national_audit"]["biocell_timeline_lags_days"])
    print("  Cross-border recall lags:", m3["tri_national_audit"]["cross_border_matched_product_recall_lags"])
    print("  UK 2026 FSN excerpt:", m3["tri_national_audit"]["uk_2026_fsn_excerpt"][:200])


if __name__ == "__main__":
    main()
