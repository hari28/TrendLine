"""
Mutual-fund comparison helpers for TrendLine.

Data: NAV history from the free mfapi.in service (AMFI schemes, one scheme code per plan/option).
mfapi gives NAVs only, NOT dividend amounts. For IDCW plans we recover payouts from the NAV data:
an IDCW plan and the Growth plan of the same fund hold the same portfolio, so their daily returns match
except on a payout day, when the IDCW NAV drops by the payout.

    payout(t) = (growth_ret(t) - idcw_ret(t)) * idcw_nav(t-1)

This is an estimate (it needs both plans, and tiny payouts below the noise threshold are missed).
Not investment advice.
"""
import json
import os
import re
import time
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests

API = "https://api.mfapi.in/mf"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
CACHE_TTL = 12 * 3600
COLORS = ["#2563eb", "#f59e0b"]

IDCW_WORDS = re.compile(r"idcw|dividend|payout|reinvest", re.I)


def is_idcw(name: str) -> bool:
    return bool(IDCW_WORDS.search(name or ""))


def _get(url: str, params=None, timeout=90, tries=3):
    """GET with retries -- mfapi.in is sometimes slow (a lookup can take 15-20 s)."""
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (k + 1))
    raise last


def _cached_json(key: str, url: str, ttl: int = CACHE_TTL):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"mf_{key}.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < ttl:
        with open(path) as f:
            return json.load(f)
    data = _get(url).json()
    with open(path, "w") as f:
        json.dump(data, f)
    return data


def all_schemes(ttl: int = 7 * 24 * 3600) -> list:
    """Every AMFI scheme [{schemeCode, schemeName}] (~38k). Slow first time (~20 s), then cached on disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, "mf_all_schemes.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < ttl:
        with open(path) as f:
            return json.load(f)
    raw = _get(API, timeout=180).json()
    slim = [{"schemeCode": x["schemeCode"], "schemeName": x["schemeName"]} for x in raw]
    with open(path, "w") as f:
        json.dump(slim, f)
    return slim


def search_schemes(query: str) -> list:
    """[{schemeCode, schemeName}] matching the query (server-side search)."""
    q = (query or "").strip()
    if len(q) < 3:
        return []
    return _get(f"{API}/search", params={"q": q}).json()


def get_nav(code) -> tuple:
    """(meta dict, NAV series indexed by date, ascending)."""
    data = _cached_json(str(code), f"{API}/{code}")
    df = pd.DataFrame(data.get("data", []))
    if df.empty:
        return data.get("meta", {}), pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    s = pd.Series(df["nav"].astype(float).values, index=df["date"]).sort_index()
    s = s[s > 0]
    return data.get("meta", {}), s[~s.index.duplicated()]


def growth_candidates(idcw_name: str, schemes: list, n: int = 8) -> list:
    """Growth plans of the same fund as an IDCW scheme, best match first."""
    head = re.split(r"\s+-\s+|\s+(?=idcw|dividend|growth)", idcw_name, flags=re.I)[0].strip().lower()
    direct = "direct" in idcw_name.lower()
    pool = [s for s in schemes
            if s["schemeName"].lower().startswith(head) and not is_idcw(s["schemeName"])
            and "growth" in s["schemeName"].lower()]
    base = re.sub(r"\s+", " ", IDCW_WORDS.sub("", idcw_name.lower()))

    def score(s):
        n_ = s["schemeName"].lower()
        return (("direct" in n_) == direct) * 1.0 + SequenceMatcher(None, base, n_.replace("growth", "")).ratio()
    return sorted(pool, key=score, reverse=True)[:n]


def guess_growth_pair(idcw_name: str, candidates: list):
    """Pick the Growth scheme whose name is closest to the IDCW one (same fund, same Direct/Regular)."""
    base = re.sub(r"\s+", " ", IDCW_WORDS.sub("", idcw_name.lower()))
    best, best_score = None, 0.0
    for c in candidates:
        n = c["schemeName"]
        if is_idcw(n) or "growth" not in n.lower():
            continue
        score = SequenceMatcher(None, base, re.sub(r"growth", "", n.lower())).ratio()
        if score > best_score:
            best, best_score = c, score
    return best


# ---------------------------------------------------------------- analytics

def detect_payouts(idcw: pd.Series, growth: pd.Series) -> pd.DataFrame:
    """Estimated IDCW payouts: DataFrame[date, payout, yield_pct] (yield on the pre-payout NAV)."""
    both = pd.concat([idcw.rename("i"), growth.rename("g")], axis=1).dropna()
    if len(both) < 30:
        return pd.DataFrame(columns=["payout", "yield_pct"])
    ret = both.pct_change().dropna()
    diff = ret["g"] - ret["i"]
    mad = float(np.median(np.abs(diff - np.median(diff)))) * 1.4826
    thr = max(0.0015, 8 * mad)  # >= 0.15% and well above the day-to-day tracking noise
    hit = diff[diff > thr]
    prev = both["i"].shift(1).reindex(hit.index)
    out = pd.DataFrame({"payout": hit * prev, "yield_pct": hit * 100})
    return out


def monthly_payouts(payouts: pd.DataFrame, start, end) -> pd.DataFrame:
    """One row per calendar month: payout per unit and yield %, zeros where nothing was paid."""
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
    m = payouts.groupby(payouts.index.to_period("M")).agg(payout=("payout", "sum"), yield_pct=("yield_pct", "sum"))
    return m.reindex(months, fill_value=0.0)


def trailing_12m_yield(monthly: pd.DataFrame) -> pd.Series:
    return monthly["yield_pct"].rolling(12).sum()


def cagr(s: pd.Series, years: float):
    if s.empty:
        return np.nan
    end = s.index[-1]
    start = end - pd.DateOffset(days=int(round(years * 365.25)))
    if s.index[0] > start + pd.Timedelta(days=10):
        return np.nan  # fund too young for this window
    base = s[:start].iloc[-1] if (s.index <= start).any() else s.iloc[0]
    return ((s.iloc[-1] / base) ** (1 / years) - 1) * 100


def max_drawdown(s: pd.Series) -> float:
    return float((s / s.cummax() - 1).min() * 100)


def returns_table(series: dict) -> pd.DataFrame:
    """series: {label: total-return NAV series}."""
    rows = {}
    for label, s in series.items():
        daily = s.pct_change().dropna()
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        rows[label] = {
            "History since": s.index[0].strftime("%d %b %Y"),
            "1Y %": cagr(s, 1), "3Y CAGR %": cagr(s, 3), "5Y CAGR %": cagr(s, 5), "10Y CAGR %": cagr(s, 10),
            "Since launch CAGR %": ((s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1) * 100 if yrs > 0.5 else np.nan,
            "Volatility % (ann.)": daily.std() * np.sqrt(252) * 100,
            "Max drawdown %": max_drawdown(s),
        }
    return pd.DataFrame(rows).T.round(2)


# ---------------------------------------------------------------- charts

def _layout(fig, title, ytitle, height=380):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      yaxis_title=ytitle, legend=dict(orientation="h", y=1.12, x=0))
    return fig


def fig_growth(series: dict, amount=10000):
    fig = go.Figure()
    for i, (label, s) in enumerate(series.items()):
        fig.add_scatter(x=s.index, y=s / s.iloc[0] * amount, name=label, line=dict(color=COLORS[i % 2], width=2))
    return _layout(fig, f"Growth of ₹{amount:,} (dividends reinvested)", "Value (₹)")


def fig_rolling(series: dict, years=1):
    fig = go.Figure()
    d = int(years * 365.25)
    for i, (label, s) in enumerate(series.items()):
        past = s.reindex(s.index - pd.Timedelta(days=d), method="ffill")
        r = pd.Series((s.values / past.values) ** (1 / years) - 1, index=s.index) * 100
        r = r[s.index >= s.index[0] + pd.Timedelta(days=d)]
        fig.add_scatter(x=r.index, y=r, name=label, line=dict(color=COLORS[i % 2], width=1.8))
    fig.add_hline(y=0, line=dict(color="#94a3b8", dash="dot"))
    return _layout(fig, f"Rolling {years}-year return (annualised)", "%")


def fig_drawdown(series: dict):
    fig = go.Figure()
    for i, (label, s) in enumerate(series.items()):
        dd = (s / s.cummax() - 1) * 100
        fig.add_scatter(x=dd.index, y=dd, name=label, line=dict(color=COLORS[i % 2], width=1.5), fill="tozeroy",
                        opacity=0.6)
    return _layout(fig, "Drawdown from previous peak", "%", height=300)


def fig_payouts(monthly: dict):
    """monthly: {label: monthly_payouts df}. Bars of monthly payout yield %."""
    fig = go.Figure()
    for i, (label, m) in enumerate(monthly.items()):
        fig.add_bar(x=m.index.to_timestamp(), y=m["yield_pct"], name=label, marker_color=COLORS[i % 2],
                    customdata=m["payout"], hovertemplate="%{y:.2f}% (₹%{customdata:.3f}/unit)")
    fig.update_layout(barmode="group")
    return _layout(fig, "Monthly IDCW payout (% of NAV)", "% of NAV")


def fig_trailing_yield(monthly: dict):
    fig = go.Figure()
    for i, (label, m) in enumerate(monthly.items()):
        t = trailing_12m_yield(m).dropna()
        fig.add_scatter(x=t.index.to_timestamp(), y=t, name=label, line=dict(color=COLORS[i % 2], width=2))
    return _layout(fig, "Trailing 12-month IDCW yield (sum of last 12 monthly payouts, % of NAV)", "%", height=320)


def payout_summary(label, m: pd.DataFrame, n_payouts: int) -> dict:
    last12 = m["yield_pct"].tail(12).sum()
    return {
        "Fund": label,
        "Months with payout": f"{int((m['yield_pct'] > 0).sum())} of {len(m)}",
        "Avg monthly yield %": round(m["yield_pct"].mean(), 3),
        "Last 12M yield %": round(last12, 2),
        "Total paid per unit ₹": round(m["payout"].sum(), 2),
    }


# ---------------------------------------------------------------- demo data (offline preview)

def demo_funds(years=10, seed=7):
    """Synthetic NAVs so the UI can be previewed without network. NOT real funds."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=int(years * 252))
    out = {}
    for name, mu, sig, pay in [("Demo Fund A (monthly IDCW)", 0.13, 0.13, lambda m: 0.0055),
                               ("Demo Fund B (irregular IDCW)", 0.15, 0.17,
                                lambda m: 0.012 if m.month % 3 == 0 else 0.0)]:
        r = rng.normal(mu / 252, sig / np.sqrt(252), len(idx))
        g = pd.Series(10 * np.cumprod(1 + r), index=idx)
        i = g.copy().values
        scale, last_m = 1.0, None
        vals = []
        for k, (d, gv) in enumerate(g.items()):
            if k > 0:
                scale *= 1 + r[k]
            key = (d.year, d.month)
            if key != last_m:
                last_m = key
                p = pay(d)
                if p > 0 and k > 0:
                    scale *= 1 - p
            vals.append(10 * scale)
        out[name] = {"growth": g.round(4), "idcw": pd.Series(vals, index=idx).round(4)}
    return out
