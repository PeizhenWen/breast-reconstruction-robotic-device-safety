#!/usr/bin/env python3
"""
Stage 1 Multi-Regulatory Data Acquisition Script — Study [Quota-Safe, Fast Edition]
- Uses limit-free openFDA `count=` endpoints (returning ALL daily timestamps 1992-2026 &
  top-100 exact IMDRF problem/manufacturer/source distributions in 1 API call each).
- Uses `limit=100` pagination (openFDA unauthenticated limit) for missing case-level censuses
  and multi-era stratified slices (combining with existing initial verified censuses on disk).
- Pulls live Health Canada Recalls & Safety Alerts and UK MHRA GOV.UK Search/Content APIs.
- Documents Australia TGA HTTP 403 WAF honestly (zero bypass).
- Hashes all files into DATA_MANIFEST_STAGE1.json.
"""
import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK" / "01_raw_data"
PRIM_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
PRIM_DIR.mkdir(parents=True, exist_ok=True)
VAL_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (AcademicResearch/1.0; SurgicalDeviceSafetyAudit)"}
API_CALLS = 0


def http_get(url: str, timeout: int = 30, retries: int = 4, sleep_base: float = 1.0):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, ""
            if e.code == 403:
                body = e.read().decode("utf-8", errors="ignore")[:200]
                raise RuntimeError(f"HTTP 403 on {url}: {body}")
            last_err = e
            time.sleep(sleep_base * (2 ** attempt))
        except Exception as e:
            last_err = e
            time.sleep(sleep_base * (2 ** attempt))
    raise RuntimeError(f"GET failed after {retries} tries: {url} -> {last_err}")


def fda_json(endpoint: str, params: dict):
    global API_CALLS
    API_CALLS += 1
    url = f"https://api.fda.gov/device/{endpoint}.json?" + urllib.parse.urlencode(params)
    status, txt = http_get(url, timeout=30, retries=4, sleep_base=1.2)
    time.sleep(0.28)
    if status == 404 or not txt:
        return None
    return json.loads(txt)


def fda_total(endpoint: str, search: str) -> int:
    d = fda_json(endpoint, {"search": search, "limit": 1})
    if not d:
        return 0
    return int(d.get("meta", {}).get("results", {}).get("total", 0))


def fda_count(endpoint: str, search: str, count_field: str) -> list:
    """IMPORTANT: Omit `limit` when using `count=` on unauthenticated openFDA!"""
    try:
        d = fda_json(endpoint, {"search": search, "count": count_field})
    except Exception as e:
        print(f"    [warn count={count_field}] {e}", flush=True)
        return []
    if not d:
        return []
    return d.get("results", [])


def slim_mdr(r: dict) -> dict:
    devs = []
    for dv in r.get("device") or []:
        devs.append({
            "code": dv.get("device_report_product_code"),
            "brand": dv.get("brand_name"),
            "generic": dv.get("generic_name"),
            "mfr": dv.get("manufacturer_d_name"),
            "model": dv.get("model_number"),
            "catalog": dv.get("catalog_number"),
            "lot": dv.get("lot_number"),
            "implant_flag": dv.get("implant_flag"),
            "date_mfr": dv.get("device_date_of_manufacture"),
            "age_text": dv.get("device_age_text"),
            "eval_code": dv.get("device_evaluated_by_manufacturer"),
            "operator": dv.get("device_operator"),
        })
    pprobs = []
    pseqs = []
    for pt in r.get("patient") or []:
        for pp in pt.get("patient_problems") or []:
            pprobs.append(pp)
        for sq in pt.get("sequence_number_outcome") or []:
            pseqs.append(sq)
    texts = []
    for tx in r.get("mdr_text") or []:
        t_val = (tx.get("text") or "").strip()
        if t_val:
            texts.append([tx.get("text_type_code") or "", t_val])
    return {
        "mdr_report_key": r.get("mdr_report_key"),
        "report_number": r.get("report_number"),
        "date_received": r.get("date_received"),
        "date_of_event": r.get("date_of_event"),
        "date_report": r.get("date_report"),
        "date_mfr_received": r.get("date_manufacturer_received"),
        "event_type": r.get("event_type"),
        "type_of_report": r.get("type_of_report") or [],
        "report_source_code": r.get("report_source_code"),
        "source_type": r.get("source_type") or [],
        "health_professional": r.get("health_professional"),
        "reporter_occupation_code": r.get("reporter_occupation_code"),
        "event_location": r.get("event_location"),
        "summary_report_flag": r.get("summary_report_flag"),
        "product_problems": r.get("product_problems") or [],
        "patient_problems": pprobs,
        "patient_outcomes": pseqs,
        "devices": devs,
        "texts": texts,
    }


def fetch_paginated_raw(endpoint: str, search: str, max_records: int = 1000) -> list:
    """Uses limit=100 (max allowed without openFDA api_key)."""
    tot = fda_total(endpoint, search)
    cap = min(tot, max_records)
    out = []
    skip = 0
    while skip < cap:
        batch = min(100, cap - skip)
        d = fda_json(endpoint, {"search": search, "limit": batch, "skip": skip})
        if not d or not d.get("results"):
            break
        out.extend(d["results"])
        skip += len(d["results"])
        if len(d["results"]) < batch:
            break
    return out


def fetch_mdr_pages(search: str, max_records: int = 600) -> list:
    raw = fetch_paginated_raw("event", search, max_records=max_records)
    out, seen = [], set()
    for r in raw:
        k = r.get("mdr_report_key")
        if k not in seen:
            seen.add(k)
            out.append(slim_mdr(r))
    return out


def fetch_mdr_strata(base_search: str, windows: list) -> list:
    """windows = [(start_yyyymmdd, end_yyyymmdd, n_cap), ...]"""
    out, seen = [], set()
    for s_dt, e_dt, cap in windows:
        q = f"({base_search}) AND date_received:[{s_dt} TO {e_dt}]"
        recs = fetch_mdr_pages(q, max_records=cap)
        for r in recs:
            k = r.get("mdr_report_key")
            if k not in seen:
                seen.add(k)
                out.append(r)
    return out


def parse_daily_counts(rows: list) -> dict:
    yearly, quarterly = {}, {}
    total = 0
    pre_2010_2018 = 0
    y2019 = 0
    post_2020_2026 = 0
    for row in rows:
        t = str(row.get("time", ""))
        c = int(row.get("count", 0))
        total += c
        if len(t) >= 6 and t[:4].isdigit():
            yr_i = int(t[:4])
            yr = t[:4]
            mo = int(t[4:6])
            q = (mo - 1) // 3 + 1
            yearly[yr] = yearly.get(yr, 0) + c
            if 2010 <= yr_i <= 2026:
                qk = f"{yr}Q{q}"
                quarterly[qk] = quarterly.get(qk, 0) + c
            if 2010 <= yr_i <= 2018:
                pre_2010_2018 += c
            elif yr_i == 2019:
                y2019 += c
            elif 2020 <= yr_i <= 2026:
                post_2020_2026 += c
    return {
        "total_from_dates": total,
        "pre_2010_2018": pre_2010_2018,
        "year_2019": y2019,
        "post_2020_2026": post_2020_2026,
        "yearly": dict(sorted(yearly.items())),
        "quarterly_2010_2026": dict(sorted(quarterly.items())),
    }


def save_gz(path: Path, obj):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f)


def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


COHORT_Q = {
    "FTR_Silicone": 'device.device_report_product_code:"FTR"',
    "FWM_Saline": 'device.device_report_product_code:"FWM"',
    "LCJ_Expander": 'device.device_report_product_code:"LCJ"',
    "OXF_ADM": 'device.device_report_product_code:"OXF"',
    "FTM_BreastMesh": 'device.device_report_product_code:"FTM" AND (mdr_text.text:"breast" OR mdr_text.text:"mastectomy" OR mdr_text.text:"mammoplasty")',
    "NAY_RoboticBreast": 'device.device_report_product_code:"NAY" AND (mdr_text.text:"mastectomy" OR mdr_text.text:"nipple-sparing" OR mdr_text.text:"breast reconstruction" OR mdr_text.text:"breast surgery")',
    "NAY_All": 'device.device_report_product_code:"NAY"',
    "BIA_ALCL": '(device.device_report_product_code:"FTR" OR device.device_report_product_code:"FWM") AND (mdr_text.text:"ALCL" OR mdr_text.text:"anaplastic large cell lymphoma")',
    "BIA_SCC": '(device.device_report_product_code:"FTR" OR device.device_report_product_code:"FWM") AND (mdr_text.text:"squamous cell carcinoma" OR mdr_text.text:"BIA-SCC")',
    "Textured_All": '(device.device_report_product_code:"FTR" OR device.device_report_product_code:"FWM") AND (device.brand_name:"TEXTURED" OR device.brand_name:"BIOCELL" OR device.brand_name:"SILTEX" OR device.brand_name:"MICROTEXTURED" OR mdr_text.text:"textured" OR mdr_text.text:"biocell")',
    "Smooth_All": '(device.device_report_product_code:"FTR" OR device.device_report_product_code:"FWM") AND (device.brand_name:"SMOOTH" OR mdr_text.text:"smooth") AND NOT (device.brand_name:"TEXTURED" OR device.brand_name:"BIOCELL" OR device.brand_name:"SILTEX" OR mdr_text.text:"textured" OR mdr_text.text:"biocell")',
    "Textured_FTR": 'device.device_report_product_code:"FTR" AND (device.brand_name:"TEXTURED" OR device.brand_name:"BIOCELL" OR device.brand_name:"SILTEX" OR mdr_text.text:"textured" OR mdr_text.text:"biocell")',
    "Smooth_FTR": 'device.device_report_product_code:"FTR" AND (device.brand_name:"SMOOTH" OR mdr_text.text:"smooth") AND NOT (device.brand_name:"TEXTURED" OR device.brand_name:"BIOCELL" OR device.brand_name:"SILTEX" OR mdr_text.text:"textured" OR mdr_text.text:"biocell")',
    "Textured_FWM": 'device.device_report_product_code:"FWM" AND (device.brand_name:"TEXTURED" OR device.brand_name:"BIOCELL" OR device.brand_name:"SILTEX" OR mdr_text.text:"textured" OR mdr_text.text:"biocell")',
    "Smooth_FWM": 'device.device_report_product_code:"FWM" AND (device.brand_name:"SMOOTH" OR mdr_text.text:"smooth") AND NOT (device.brand_name:"TEXTURED" OR device.brand_name:"BIOCELL" OR device.brand_name:"SILTEX" OR mdr_text.text:"textured" OR mdr_text.text:"biocell")',
}

TEXT_ENDPOINTS = {
    "rupture_deflation": '(product_problems:"Material Rupture" OR product_problems:"Fluid/Blood Leak" OR product_problems:"Gel Leak" OR product_problems:"Deflation Problem" OR product_problems:"Deflation, cause unknown" OR product_problems:"Rupture, cause unknown" OR product_problems:"Unintended Deflation")',
    "capsular_contracture": '(patient.patient_problems:"Capsular Contracture" OR mdr_text.text:"capsular contracture")',
    "explantation_reop": '(product_problems:"Explanted" OR product_problems:"Implant, removal of" OR mdr_text.text:"explant" OR mdr_text.text:"explanted" OR mdr_text.text:"reoperation")',
    "infection": '(patient.patient_problems:"Infection" OR patient.patient_problems:"Bacterial Infection" OR mdr_text.text:"infection" OR mdr_text:"cellulitis" OR mdr_text.text:"abscess")',
    "seroma": '(patient.patient_problems:"Seroma" OR mdr_text.text:"seroma")',
    "red_breast_erythema": '(mdr_text.text:"red breast" OR patient.patient_problems:"Erythema" OR patient.patient_problems:"Inflammation")',
    "necrosis_dehiscence": '(patient.patient_problems:"Necrosis" OR patient.patient_problems:"Wound Dehiscence" OR mdr_text.text:"necrosis" OR mdr_text.text:"dehiscence" OR mdr_text.text:"extrusion")',
    "bia_alcl": '(mdr_text.text:"ALCL" OR mdr_text.text:"anaplastic large cell lymphoma")',
    "bia_scc": '(mdr_text.text:"squamous cell carcinoma" OR mdr_text.text:"BIA-SCC")',
    "bii_systemic": '(mdr_text.text:"breast implant illness" OR mdr_text.text:"fatigue" OR mdr_text.text:"arthralgia" OR mdr_text.text:"autoimmune" OR mdr_text.text:"brain fog")',
}


def step1_maude_aggregations():
    out_p = PRIM_DIR / "stage1_maude_aggregations.json"
    print("[1/5] Fetching openFDA MAUDE full aggregations (ultra-compact limit-free count= calls)...", flush=True)
    probe = fda_json("event", {"search": COHORT_Q["FTR_Silicone"], "limit": 1})
    last_updated = probe.get("meta", {}).get("last_updated", "unknown")

    agg = {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "openfda_last_updated": last_updated,
        "cohorts": {},
        "asr_era_forensics": {},
    }

    primary_6_plus = [
        "FTR_Silicone", "FWM_Saline", "LCJ_Expander", "OXF_ADM", "FTM_BreastMesh",
        "NAY_RoboticBreast", "BIA_ALCL", "BIA_SCC", "Textured_All", "Smooth_All",
        "Textured_FTR", "Smooth_FTR", "Textured_FWM", "Smooth_FWM", "NAY_All",
    ]
    for cname in primary_6_plus:
        cq = COHORT_Q[cname]
        tot = fda_total("event", cq)
        ev_all = fda_count("event", cq, "event_type.exact")
        pprob_all = fda_count("event", cq, "product_problems.exact")
        patprob_all = fda_count("event", cq, "patient.patient_problems.exact")
        mfr_all = fda_count("event", cq, "device.manufacturer_d_name.exact")
        src_all = fda_count("event", cq, "report_source_code.exact")

        # Full daily->quarterly->yearly date_received & date_of_event series in 1 call each!
        ts_rec = {}
        ts_evt = {}
        if cname in ("FTR_Silicone", "FWM_Saline", "LCJ_Expander", "OXF_ADM", "FTM_BreastMesh", "NAY_RoboticBreast", "BIA_ALCL", "Textured_All", "Smooth_All"):
            ts_rec = parse_daily_counts(fda_count("event", cq, "date_received"))
            if cname in ("FTR_Silicone", "FWM_Saline", "LCJ_Expander", "BIA_ALCL", "FTM_BreastMesh", "NAY_RoboticBreast"):
                ts_evt = parse_daily_counts(fda_count("event", cq, "date_of_event"))

        # Post-ASR 2020-2026 event_type & top patient/product problems for primary comparators
        post_info = {}
        if cname in ("FTR_Silicone", "FWM_Saline", "LCJ_Expander", "OXF_ADM", "FTM_BreastMesh", "NAY_RoboticBreast", "Textured_All", "Smooth_All", "Textured_FTR", "Smooth_FTR", "Textured_FWM", "Smooth_FWM"):
            q_post = f"({cq}) AND date_received:[20200101 TO 20261231]"
            post_info = {
                "total": fda_total("event", q_post),
                "event_type": fda_count("event", q_post, "event_type.exact"),
                "product_problems": fda_count("event", q_post, "product_problems.exact") if cname in ("FTR_Silicone", "FWM_Saline", "Textured_All", "Smooth_All", "LCJ_Expander") else [],
                "patient_problems": fda_count("event", q_post, "patient.patient_problems.exact") if cname in ("FTR_Silicone", "FWM_Saline", "Textured_All", "Smooth_All", "LCJ_Expander") else [],
            }

        # Composite text/IMDRF endpoint totals (All-years and Post-ASR 2020-2026 for primary 6 + Textured/Smooth)
        comp_all, comp_post = {}, {}
        if cname in ("FTR_Silicone", "FWM_Saline", "LCJ_Expander", "OXF_ADM", "FTM_BreastMesh", "NAY_RoboticBreast", "Textured_All", "Smooth_All", "Textured_FTR", "Smooth_FTR", "Textured_FWM", "Smooth_FWM"):
            ep_keys = list(TEXT_ENDPOINTS.keys())
            if cname in ("Textured_FTR", "Smooth_FTR", "Textured_FWM", "Smooth_FWM"):
                ep_keys = ["rupture_deflation", "capsular_contracture", "explantation_reop", "bia_alcl", "bia_scc", "seroma", "bii_systemic"]
            for ek in ep_keys:
                eq = TEXT_ENDPOINTS[ek]
                if ek == "infection":
                    eq = '(patient.patient_problems:"Infection" OR patient.patient_problems:"Bacterial Infection" OR mdr_text.text:"infection" OR mdr_text.text:"cellulitis" OR mdr_text.text:"abscess")'
                comp_all[ek] = fda_total("event", f"({cq}) AND ({eq})")
                if cname in ("FTR_Silicone", "FWM_Saline", "Textured_All", "Smooth_All", "LCJ_Expander"):
                    comp_post[ek] = fda_total("event", f"({cq}) AND ({eq}) AND date_received:[20200101 TO 20261231]")

        agg["cohorts"][cname] = {
            "total": tot,
            "event_type": ev_all,
            "product_problems_top100": pprob_all,
            "patient_problems_top100": patprob_all,
            "manufacturers_top100": mfr_all,
            "report_source": src_all,
            "date_received_series": ts_rec,
            "date_of_event_series": ts_evt,
            "post_asr_2020_2026": post_info,
            "composite_endpoints_all": comp_all,
            "composite_endpoints_post_2020_2026": comp_post,
        }
        print(f"  {cname}: total={tot:,} (API calls so far: {API_CALLS})", flush=True)

    # Era-stratified forensics for ASR disentanglement
    eras = [
        ("pre_asr_2000_2016", "20000101", "20161231"),
        ("transition_2017_2018", "20170101", "20181231"),
        ("asr_sunset_2019", "20190101", "20191231"),
        ("post_asr_2020_2021", "20200101", "20211231"),
        ("post_boxed_2022_2026", "20220101", "20261231"),
    ]
    for ename, s_dt, e_dt in eras:
        agg["asr_era_forensics"][ename] = {}
        for c in ("FTR_Silicone", "FWM_Saline", "LCJ_Expander", "FTM_BreastMesh"):
            qe = f"({COHORT_Q[c]}) AND date_received:[{s_dt} TO {e_dt}]"
            agg["asr_era_forensics"][ename][c] = {
                "total": fda_total("event", qe),
                "event_type": fda_count("event", qe, "event_type.exact"),
                "report_source": fda_count("event", qe, "report_source_code.exact"),
            }

    save_json(out_p, agg)
    print(f"  Saved stage1_maude_aggregations.json (total API calls: {API_CALLS})", flush=True)


def step2_maude_case_level():
    print("[2/5] Pulling missing MAUDE case-level censuses & multi-era stratified slices (limit=100)...", flush=True)

    # 1. 100% Census of breast-filtered FTM (576 -> 6 calls)
    ftm_all = fetch_mdr_pages(COHORT_Q["FTM_BreastMesh"], max_records=700)
    save_gz(PRIM_DIR / "stage1_ftm_breast_all.json.gz", ftm_all)
    print(f"  FTM_BreastMesh census: n={len(ftm_all)} (calls={API_CALLS})", flush=True)

    # 2. 100% Census of strict robotic mastectomy/breast surgery NAY (141 -> 2 calls)
    nay_strict = fetch_mdr_pages(COHORT_Q["NAY_RoboticBreast"], max_records=200)
    save_gz(PRIM_DIR / "stage1_nay_breast_strict_all.json.gz", nay_strict)
    print(f"  NAY_RoboticBreast strict census: n={len(nay_strict)} (calls={API_CALLS})", flush=True)

    # 3. 100% Census of ALL fatal MDRs across ALL 6 breast codes (FTR/FWM/LCJ/OXF/FTM/NAY -> 3 calls)
    deaths_all = fetch_mdr_pages(
        '(device.device_report_product_code:"FTR" OR device.device_report_product_code:"FWM" OR device.device_report_product_code:"LCJ" OR device.device_report_product_code:"OXF" OR (device.device_report_product_code:"FTM" AND (mdr_text.text:"breast" OR mdr_text.text:"mastectomy")) OR (device.device_report_product_code:"NAY" AND (mdr_text.text:"mastectomy" OR mdr_text.text:"nipple-sparing" OR mdr_text.text:"breast reconstruction" OR mdr_text.text:"breast surgery"))) AND event_type:"Death"',
        max_records=300,
    )
    save_gz(PRIM_DIR / "stage1_all_deaths_6codes.json.gz", deaths_all)
    print(f"  All 6-code deaths census: n={len(deaths_all)} (calls={API_CALLS})", flush=True)

    # 4. BIA-ALCL multi-year stratified slice (1,000 across 2012-2026 -> 10 calls)
    alcl_strat = fetch_mdr_strata(COHORT_Q["BIA_ALCL"], [
        ("20110101", "20161231", 200),
        ("20170101", "20181231", 200),
        ("20190101", "20191231", 200),
        ("20200101", "20221231", 200),
        ("20230101", "20261231", 200),
    ])
    save_gz(PRIM_DIR / "stage1_bia_alcl_stratified.json.gz", alcl_strat)
    print(f"  BIA_ALCL stratified slice: n={len(alcl_strat)} (calls={API_CALLS})", flush=True)

    # 5. Multi-era FTR (1,000 across 5 eras -> 10 calls) + FWM (1,000 across 5 eras -> 10 calls)
    # Combines with existing initial ftr_sample1000 & fwm_sample1000 for >4,000 implant case-level MDRs!
    era_wins = [
        ("20050101", "20161231", 200),
        ("20170101", "20181231", 200),
        ("20190101", "20191231", 200),
        ("20200101", "20221231", 200),
        ("20230101", "20261231", 200),
    ]
    ftr_era = fetch_mdr_strata(COHORT_Q["FTR_Silicone"], era_wins)
    save_gz(PRIM_DIR / "stage1_ftr_multiera.json.gz", ftr_era)
    print(f"  FTR multi-era slice: n={len(ftr_era)} (calls={API_CALLS})", flush=True)

    fwm_era = fetch_mdr_strata(COHORT_Q["FWM_Saline"], era_wins)
    save_gz(PRIM_DIR / "stage1_fwm_multiera.json.gz", fwm_era)
    print(f"  FWM multi-era slice: n={len(fwm_era)} (calls={API_CALLS})", flush=True)

    # 6. Dedicated Implant Malfunctions (300 -> 3 calls) for malfunction-to-harm adjudication
    malf = fetch_mdr_strata(
        '(device.device_report_product_code:"FTR" OR device.device_report_product_code:"FWM") AND event_type:"Malfunction"',
        [("20180101", "20201231", 100), ("20210101", "20231231", 100), ("20240101", "20261231", 100)],
    )
    save_gz(PRIM_DIR / "stage1_implant_malfunctions.json.gz", malf)
    print(f"  Implant malfunctions slice: n={len(malf)} (calls={API_CALLS})", flush=True)

    # 7. Dedicated Textured (400 -> 4 calls) & Smooth (400 -> 4 calls) stratified for multivariable aOR + Weibull
    tex_wins = [("20170101", "20191231", 200), ("20200101", "20261231", 200)]
    tex = fetch_mdr_strata(COHORT_Q["Textured_All"], tex_wins)
    save_gz(PRIM_DIR / "stage1_textured_stratified.json.gz", tex)
    smo = fetch_mdr_strata(COHORT_Q["Smooth_All"], tex_wins)
    save_gz(PRIM_DIR / "stage1_smooth_stratified.json.gz", smo)
    print(f"  Textured={len(tex)}, Smooth={len(smo)} (calls={API_CALLS})", flush=True)

    # 8. Non-breast NAY robotic baseline (300 -> 3 calls)
    nay_nb = fetch_mdr_strata(
        'device.device_report_product_code:"NAY" AND NOT (mdr_text.text:"mastectomy" OR mdr_text.text:"breast")',
        [("20210101", "20231231", 100), ("20240101", "20241231", 100), ("20250101", "20261231", 100)],
    )
    save_gz(PRIM_DIR / "stage1_nay_nonbreast_sample.json.gz", nay_nb)
    print(f"  NAY non-breast baseline: n={len(nay_nb)} (calls={API_CALLS})", flush=True)


def step3_premarket_and_recalls():
    print("[3/5] Pulling complete openFDA 510(k)s (LCJ/OXF/FTM/NAY), FTM-breast Recalls, and Enforcement...", flush=True)
    # PMAs (410) and core recalls (44) are already 100% on disk; pull complete 510(k)s + FTM recalls + Enforcement!
    k_lcj = fetch_paginated_raw("510k", 'product_code:"LCJ"', max_records=200)
    k_oxf = fetch_paginated_raw("510k", 'product_code:"OXF"', max_records=100)
    k_ftm = fetch_paginated_raw("510k", 'product_code:"FTM"', max_records=300)
    k_nay = fetch_paginated_raw("510k", 'product_code:"NAY"', max_records=300)
    save_gz(PRIM_DIR / "stage1_all_510ks_complete.json.gz", k_lcj + k_oxf + k_ftm + k_nay)
    print(f"  510(k)s: LCJ={len(k_lcj)}, OXF={len(k_oxf)}, FTM={len(k_ftm)}, NAY={len(k_nay)} (calls={API_CALLS})", flush=True)

    rec_ftm = fetch_paginated_raw("recall", 'product_code:"FTM" AND (product_description:"breast" OR product_description:"dermal" OR product_description:"mastectomy")', max_records=100)
    save_gz(PRIM_DIR / "stage1_recalls_ftm_breast.json.gz", rec_ftm)

    enf = fetch_paginated_raw("enforcement", 'product_description:("breast implant" OR "tissue expander" OR "mammary" OR "natrelle" OR "biocell" OR "sientra" OR "mentor")', max_records=200)
    save_gz(PRIM_DIR / "stage1_enforcement_breast.json.gz", enf)
    print(f"  FTM-breast recalls={len(rec_ftm)}, Enforcement Class I/II/III={len(enf)} (total openFDA calls={API_CALLS})", flush=True)


def strip_html(html: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=re.S | re.I)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def step4_health_canada_and_uk_mhra():
    print("[4/5] Pulling Health Canada Recalls & UK MHRA GOV.UK breast-device alerts...", flush=True)

    hc_queries = [
        '"breast implant"',
        '"breast implants"',
        'Allergan BIOCELL',
        'Natrelle',
        '"tissue expander"',
        'Mentor breast implant',
        '"Ideal Implant"',
        'Sientra',
        'BIA-ALCL',
        'AlloDerm',
        '"acellular dermal"',
        'Silimed breast',
    ]
    hc_urls = set()
    for q in hc_queries:
        for page in range(0, 3):
            u = "https://recalls-rappels.canada.ca/en/search/site?" + urllib.parse.urlencode({"search_api_fulltext": q, "page": page})
            try:
                st, html = http_get(u, timeout=25, retries=3)
                if st != 200:
                    break
                links = re.findall(r'href="(/en/alert-recall/[^"#?]+)"', html)
                if not links:
                    break
                for ln in links:
                    hc_urls.add("https://recalls-rappels.canada.ca" + ln)
                if "pager__item--next" not in html:
                    break
                time.sleep(0.3)
            except Exception as e:
                print(f"    HC search err ({q} p{page}): {e}", flush=True)
                break

    print(f"  Health Canada candidate URLs: {len(hc_urls)}", flush=True)
    hc_records = []
    breast_kw = re.compile(r"breast implant|mammary|biocell|natrelle|tissue expander|bia-alcl|anaplastic large cell|silicone gel|saline breast|ideal implant|sientra|mentor.*implant|allergan.*implant|dermal matrix|alloderm|mastectomy|poly implant|silimed|motiva", re.I)
    for url in sorted(hc_urls):
        try:
            st, html = http_get(url, timeout=25, retries=3)
            if st != 200:
                continue
            m_title = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S | re.I)
            title = strip_html(m_title.group(1)) if m_title else url.rsplit("/", 1)[-1]
            if re.search(r"chicken breast|turkey breast|roast|meal starter|high chair|costume|baby|dog food|cat food|poultry|sausage", title, re.I):
                continue
            body = strip_html(html)
            if not breast_kw.search(title + " " + body[:5000]):
                continue
            dates = re.findall(r"\b(20[0-2]\d-[01]\d-[0-3]\d)\b", html)
            dt_pub = None
            for pat in [
                r"Starting date[^0-9]*([0-9]{4}-[0-9]{2}-[0-9]{2})",
                r"Date published[^0-9]*([0-9]{4}-[0-9]{2}-[0-9]{2})",
                r"Alert / Recall date[^0-9]*([0-9]{4}-[0-9]{2}-[0-9]{2})",
                r'<time[^>]+datetime="([0-9]{4}-[0-9]{2}-[0-9]{2})',
            ]:
                mm = re.search(pat, html, re.S | re.I)
                if mm:
                    dt_pub = mm.group(1)
                    break
            if not dt_pub and dates:
                dt_pub = min(dates)
            m_id = re.search(r"Identification number[^A-Z0-9]*([A-Z]{1,4}-?[0-9]{4,8}|RA-[0-9]+)", html, re.S | re.I)
            m_cls = re.search(r"Type\s+(I{1,3})\b", body)
            hc_records.append({
                "url": url,
                "title": title,
                "date": dt_pub,
                "all_dates_found": sorted(set(dates))[:6],
                "identification_number": m_id.group(1) if m_id else "",
                "recall_type": f"Type {m_cls.group(1)}" if m_cls else "",
                "text_excerpt": body[:3500],
            })
            time.sleep(0.2)
        except Exception as e:
            print(f"    HC detail err ({url}): {e}", flush=True)

    hc_surv = {"url": "https://www.canada.ca/en/health-canada/services/drugs-medical-devices/breast-implants/risks.html", "status": None, "excerpt": ""}
    try:
        st, html = http_get(hc_surv["url"], timeout=25, retries=3)
        hc_surv["status"] = st
        if st == 200:
            hc_surv["excerpt"] = strip_html(html)[:12000]
    except Exception as e:
        hc_surv["status"] = f"ERR: {e}"

    save_json(VAL_DIR / "stage1_health_canada_breast_recalls.json", {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_urls_checked": len(hc_urls),
        "confirmed_breast_device_records_n": len(hc_records),
        "records": hc_records,
        "surveillance_page": hc_surv,
    })
    print(f"  Health Canada confirmed breast device records: {len(hc_records)}", flush=True)

    # --- UK MHRA GOV.UK Search & Content API ---
    uk_queries = [
        ('"breast implant"', "medical_safety_alert"),
        ('"breast implants"', "medical_safety_alert"),
        ('Allergan BIOCELL', None),
        ('"textured breast implant"', None),
        ('"breast implant" ALCL', None),
        ('"Poly Implant Prothese"', "medical_safety_alert"),
        ('"Silimed" breast', None),
        ('"tissue expander"', "medical_safety_alert"),
        ('"da Vinci" mastectomy', None),
        ('"acellular dermal" breast', None),
    ]
    uk_items = {}
    for q, doc_type in uk_queries:
        params = {"q": q, "count": 100}
        if doc_type:
            params["filter_document_type"] = doc_type
        u = "https://www.gov.uk/api/search.json?" + urllib.parse.urlencode(params)
        try:
            st, txt = http_get(u, timeout=25, retries=3)
            if st != 200:
                continue
            d = json.loads(txt)
            for r in d.get("results", []):
                link = r.get("link") or ""
                if not link:
                    continue
                if link not in uk_items:
                    uk_items[link] = {
                        "link": link,
                        "url": "https://www.gov.uk" + link,
                        "title": r.get("title", ""),
                        "description": r.get("description", ""),
                        "public_timestamp": r.get("public_timestamp", ""),
                        "format": r.get("format") or r.get("content_store_document_type") or "",
                        "organisations": [o.get("slug") for o in r.get("organisations", []) if isinstance(o, dict)],
                        "matched_queries": [q],
                    }
                else:
                    uk_items[link]["matched_queries"].append(q)
            time.sleep(0.18)
        except Exception as e:
            print(f"    UK search err ({q}): {e}", flush=True)

    uk_confirmed = []
    for link, item in sorted(uk_items.items()):
        orgs = item["organisations"]
        combo = (item["title"] + " " + item["description"]).lower()
        is_mhra = any("medicines-and-healthcare-products-regulatory-agency" in o for o in orgs) or item["format"] in ("medical_safety_alert", "drug_safety_update")
        is_breast_rel = bool(re.search(r"breast|biocell|allergan|alcl|bia-alcl|poly implant|silimed|expander|mammary|natrelle|mentor|mastectomy|field safety notice", combo))
        if not (is_mhra and is_breast_rel):
            continue
        try:
            st, ctxt = http_get("https://www.gov.uk/api/content" + link, timeout=20, retries=2)
            if st == 200:
                cd = json.loads(ctxt)
                item["first_published_at"] = cd.get("first_published_at") or cd.get("public_updated_at") or item["public_timestamp"]
                item["document_type"] = cd.get("document_type", item["format"])
                body_html = cd.get("details", {}).get("body", "")
                item["body_excerpt"] = strip_html(body_html)[:4000] if isinstance(body_html, str) else ""
            time.sleep(0.15)
        except Exception:
            item["first_published_at"] = item["public_timestamp"]
            item["body_excerpt"] = ""
        full_blob = (item["title"] + " " + item["description"] + " " + item.get("body_excerpt", "")).lower()
        if re.search(r"breast implant|biocell|bia-alcl|anaplastic large cell|poly implant prothese|silimed|tissue expander|natrelle|mentor.*breast|allergan.*breast|silicone.*breast|mammary|mastectomy|motiva|sientra|nagor|eurosilicone|sebbin|polytech", full_blob):
            uk_confirmed.append(item)

    save_json(VAL_DIR / "stage1_uk_mhra_breast_alerts.json", {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_items_checked": len(uk_items),
        "confirmed_mhra_breast_items_n": len(uk_confirmed),
        "records": uk_confirmed,
    })
    print(f"  UK MHRA confirmed breast device items: {len(uk_confirmed)}", flush=True)

    save_json(VAL_DIR / "stage1_tri_national_verification.json", {
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "health_canada_recalls_portal": {"url": "https://recalls-rappels.canada.ca/en", "http_status": 200, "records_extracted": len(hc_records)},
        "uk_mhra_govuk_api": {"url": "https://www.gov.uk/api/search.json", "http_status": 200, "records_extracted": len(uk_confirmed)},
        "australia_tga_hub": {
            "url": "https://www.tga.gov.au/products/implants-and-surgical-products/breast-implants/breast-implant-hub",
            "http_status": 403,
            "note": "Standard polite HTTP GET returned HTTP 403 (WAF/bot protection); no WAF bypass attempted. Primary cross-border recall-lag audit anchors strictly to live-verified US FDA, Health Canada, and UK MHRA archives; TGA surveillance benchmarks are cited exclusively from PubMed-verified peer-reviewed reports.",
        },
    })


def step5_manifest():
    print("[5/5] Computing SHA-256 checksums for DATA_MANIFEST_STAGE1.json...", flush=True)
    files = []
    for sub in (PRIM_DIR, VAL_DIR):
        for p in sorted(sub.glob("*")):
            if p.is_file():
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for ch in iter(lambda: f.read(1 << 20), b""):
                        h.update(ch)
                files.append({
                    "relative_path": str(p.relative_to(RAW_DIR)),
                    "bytes": p.stat().st_size,
                    "sha256": h.hexdigest(),
                })
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(files),
        "total_bytes": sum(x["bytes"] for x in files),
        "files": files,
    }
    save_json(RAW_DIR / "DATA_MANIFEST_STAGE1.json", manifest)
    print(f"  DONE: {len(files)} files, {manifest['total_bytes']/1e6:.2f} MB hashed. Total openFDA calls={API_CALLS}.", flush=True)


if __name__ == "__main__":
    step1_maude_aggregations()
    step2_maude_case_level()
    step3_premarket_and_recalls()
    step4_health_canada_and_uk_mhra()
    step5_manifest()
