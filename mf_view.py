"""Streamlit UI for the 🏦 Mutual Funds tab. Data/analytics live in mf.py."""
import pandas as pd
import streamlit as st

import mf

PERIODS = {"3Y": 3, "5Y": 5, "10Y": 10, "Max": None}


@st.cache_data(ttl=24 * 3600, show_spinner="Loading the AMFI scheme list (first time only, ~20 s)...")
def _schemes():
    return mf.all_schemes()


def _pick_fund(slot: int, default_q: str):
    """Type-to-filter scheme picker -> (label, growth series, idcw series or None)."""
    st.markdown(f"**Fund {'AB'[slot]}**")
    try:
        schemes = _schemes()
    except Exception as e:
        st.error(f"Could not load the fund list from mfapi.in: {e}")
        return None
    direct_only = st.checkbox("Direct plans only", value=True, key=f"mf_d{slot}")
    pool = [s for s in schemes if not direct_only or "direct" in s["schemeName"].lower()]
    names = {s["schemeName"]: s for s in pool}
    sel_name = st.selectbox(
        "Fund — click and start typing to filter", list(names), index=None, key=f"mf_s{slot}",
        placeholder="e.g. nippon small cap  (type part of the name, in order)")
    if not sel_name:
        st.caption("Start typing a fund name; the list narrows as you type.")
        return None
    sel = names[sel_name]
    growth_rec, idcw_rec = sel, None
    if mf.is_idcw(sel_name):
        idcw_rec = sel
        cands = mf.growth_candidates(sel_name, schemes)
        if not cands:
            st.warning("No matching Growth plan found, so payouts can't be estimated for this fund.")
            growth_rec = None
        else:
            cmap = {c["schemeName"]: c for c in cands}
            gsel = st.selectbox("Paired Growth plan (used to estimate payouts)", list(cmap), key=f"mf_g{slot}")
            growth_rec = cmap[gsel]
    try:
        meta, g = mf.get_nav(growth_rec["schemeCode"]) if growth_rec else ({}, pd.Series(dtype=float))
        i = mf.get_nav(idcw_rec["schemeCode"])[1] if idcw_rec else None
    except Exception as e:
        st.error(f"Could not download NAV history: {e}")
        return None
    return sel_name[:60], g, i


def render_mutual_funds():
    st.title("🏦 Mutual Fund Comparison")
    st.caption("NAV data: mfapi.in (AMFI). IDCW payouts are estimated from the NAV gap between the IDCW and Growth "
               "plans of the same fund. Past returns and yields don't guarantee future ones. Not investment advice.")
    c0, c1, c2 = st.columns([2, 1, 1])
    period = c0.radio("Period", list(PERIODS), index=1, horizontal=True, key="mf_period")
    demo = c1.checkbox("Demo data (offline preview)", value=False, key="mf_demo")
    amount = c2.number_input("Invest ₹", 1000, 10_000_000, 10_000, step=1000, key="mf_amt")

    funds = []
    if demo:
        st.info("Demo mode: synthetic funds, not real data.")
        for name, d in mf.demo_funds().items():
            funds.append((name, d["growth"], d["idcw"]))
    else:
        cols = st.columns(2)
        for k in range(2):
            with cols[k]:
                r = _pick_fund(k, "")
                if r and len(r[1]):
                    funds.append(r)
    if len(funds) < 2:
        st.info("Pick two funds to compare.")
        return

    yrs = PERIODS[period]
    tot, monthly, rows = {}, {}, []
    for label, g, i in funds:
        if yrs:
            g = g[g.index >= g.index[-1] - pd.DateOffset(years=yrs)]
        tot[label] = g
        if i is not None:
            i = i[i.index >= g.index[0]]
            p = mf.detect_payouts(i, g)
            monthly[label] = mf.monthly_payouts(p, g.index[0], g.index[-1])
            rows.append(mf.payout_summary(label, monthly[label], len(p)))

    st.subheader("Returns (dividends reinvested)")
    st.dataframe(mf.returns_table(tot), use_container_width=True)
    st.plotly_chart(mf.fig_growth(tot, amount), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(mf.fig_rolling(tot, 1), use_container_width=True)
    b.plotly_chart(mf.fig_drawdown(tot), use_container_width=True)

    st.subheader("IDCW payouts")
    if not monthly:
        st.caption("Select IDCW plans to see monthly payouts and yield.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.plotly_chart(mf.fig_payouts(monthly), use_container_width=True)
    st.plotly_chart(mf.fig_trailing_yield(monthly), use_container_width=True)
    st.caption("A payout lowers the NAV by the same amount, so it is not extra return — compare funds on the total "
               "return above, and treat yield as the cash you receive.")
