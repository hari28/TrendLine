"""
Fund universe + screener data for the Mutual Funds tab (no Streamlit/plotly here).

Universe: AMFI's official daily NAV file (https://www.amfiindia.com/spages/NAVAll.txt) -- every scheme with its
category and fund house. Returns: computed from mfapi.in NAV history, on demand for the funds currently filtered
(thousands of schemes x full history would be too slow), cached on disk by mf.get_nav.
"""
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import mf

NAVALL_URL = "https://www.amfiindia.com/spages/NAVAll.txt"
NAVALL_CACHE = os.path.join(mf.CACHE_DIR, "mf_navall.txt")
NAVALL_TTL = 6 * 3600

_CAT = re.compile(r"^\s*(Open Ended|Close Ended|Interval Fund)\s*Schemes?\s*\((.+)\)\s*$", re.I)
PERIODS = [("1M", 1 / 12), ("3M", 0.25), ("6M", 0.5), ("1Y", 1), ("3Y", 3), ("5Y", 5)]
RET_COLS = [f"{p} %" for p, _ in PERIODS]


def parse_navall(text: str) -> pd.DataFrame:
    """AMFI NAVAll.txt -> DataFrame[code, name, nav, date, structure, group, category, amc, plan, option]."""
    rows, structure, group, category, amc = [], "", "", "", ""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("scheme code"):
            continue
        if ";" not in line:
            m = _CAT.match(line)
            if m:
                structure = m.group(1).title()
                inner = m.group(2).strip()
                parts = [p.strip() for p in inner.split(" - ", 1)]
                group = parts[0].replace(" Scheme", "").strip()
                category = parts[1] if len(parts) > 1 else parts[0]
            else:
                amc = line
            continue
        f = [x.strip() for x in line.split(";")]
        if len(f) < 6 or not f[0].isdigit():
            continue
        try:
            nav = float(f[4])
        except ValueError:
            continue  # "N.A." etc.
        rows.append((int(f[0]), f[3], nav, f[5], structure, group, category, amc))
    df = pd.DataFrame(rows, columns=["code", "name", "nav", "date", "structure", "group", "category", "amc"])
    if df.empty:
        return df
    low = df["name"].str.lower()
    df["plan"] = np.where(low.str.contains("direct"), "Direct", "Regular")
    df["option"] = np.where(df["name"].map(mf.is_idcw), "IDCW", np.where(low.str.contains("growth"), "Growth", "Other"))
    df["amc"] = df["amc"].str.replace(r"\s*Mutual Fund\s*$", "", regex=True)
    return df.drop_duplicates("code").reset_index(drop=True)


def load_universe(force: bool = False) -> pd.DataFrame:
    os.makedirs(mf.CACHE_DIR, exist_ok=True)
    fresh = os.path.exists(NAVALL_CACHE) and time.time() - os.path.getmtime(NAVALL_CACHE) < NAVALL_TTL
    if force or not fresh:
        text = mf._get(NAVALL_URL, timeout=120).text
        with open(NAVALL_CACHE, "w", encoding="utf-8") as f:
            f.write(text)
    with open(NAVALL_CACHE, encoding="utf-8") as f:
        return parse_navall(f.read())


def filter_universe(df, group=None, category=None, amcs=None, plan="Direct", option="Growth", query="") -> pd.DataFrame:
    out = df
    if group and group != "All":
        out = out[out["group"] == group]
    if category and category != "All":
        out = out[out["category"] == category]
    if amcs:
        out = out[out["amc"].isin(amcs)]
    if plan != "Both":
        out = out[out["plan"] == plan]
    if option != "All":
        out = out[out["option"] == option]
    for tok in (query or "").lower().split():
        out = out[out["name"].str.lower().str.contains(re.escape(tok))]
    return out


def period_returns(s: pd.Series) -> dict:
    """Return % per period: absolute for <=6M, annualised (CAGR) for 1Y+. NaN if the fund is too young."""
    out = {f"{p} %": np.nan for p, _ in PERIODS}
    if s is None or len(s) < 2:
        return out
    end = s.index[-1]
    for p, yrs in PERIODS:
        start = end - pd.DateOffset(days=int(round(yrs * 365.25)))
        if s.index[0] > start + pd.Timedelta(days=7):
            continue
        base = s[:start].iloc[-1] if (s.index <= start).any() else s.iloc[0]
        r = s.iloc[-1] / base
        out[f"{p} %"] = (r - 1) * 100 if yrs <= 0.5 else (r ** (1 / yrs) - 1) * 100
    return out


def _one(code):
    try:
        return code, period_returns(mf.get_nav(code)[1]), None
    except Exception as e:  # noqa: BLE001
        return code, period_returns(None), str(e)[:80]


def load_returns(codes, workers: int = 8, progress=None) -> pd.DataFrame:
    """DataFrame indexed by scheme code with the RET_COLS. Fetches mfapi histories in parallel (disk-cached)."""
    rows, done = {}, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for code, r, _err in ex.map(_one, list(codes)):
            rows[code] = r
            done += 1
            if progress:
                progress(done / max(len(codes), 1))
    return pd.DataFrame.from_dict(rows, orient="index", columns=RET_COLS)


def rank_in_category(table: pd.DataFrame, col: str, cat_col: str = "category") -> pd.Series:
    """Percentile rank (100 = best) of each fund within its own category, for the chosen return column."""
    return table.groupby(cat_col)[col].rank(pct=True).mul(100).round(0)
