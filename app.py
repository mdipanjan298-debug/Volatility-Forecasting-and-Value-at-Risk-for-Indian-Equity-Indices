"""Interactive dashboard.  Run first:  python run_all.py     then:  streamlit run app.py"""
import json
import numpy as np
import pandas as pd
import streamlit as st

import config as C

st.set_page_config(page_title="Volatility & VaR - Nifty", layout="wide")
st.title("Volatility forecasting and VaR for Nifty 50 and Bank Nifty")

if not (C.RESULTS / "run_meta.json").exists():
    st.error("No results found. Run `python run_all.py` first.")
    st.stop()

meta = json.loads((C.RESULTS / "run_meta.json").read_text())
if meta.get("synthetic"):
    st.warning("These results come from SYNTHETIC test data, not the Indian market.")
st.caption(f"Data: {meta['source']} | window {meta['window']} days | re-fit every {meta['refit_every']} days")

name = st.sidebar.selectbox("Index", list(C.INDICES))
tag = name.replace(" ", "_")


@st.cache_data
def tbl(key):
    return pd.read_csv(C.RESULTS / f"{tag}__{key}.csv", index_col=0)


@st.cache_data
def fcs():
    return pd.read_csv(C.RESULTS / f"forecasts_{tag}.csv", index_col=0, parse_dates=True)


@st.cache_data
def var():
    return pd.read_csv(C.RESULTS / f"var_{tag}.csv", parse_dates=["date"])


def fig(tagname):
    p = C.FIGS / f"{tag}_{tagname}.png"
    if p.exists():
        st.image(str(p), use_container_width=True)


t1, t2, t3, t4, t5 = st.tabs(["Stylised facts", "In-sample", "Forecasts", "VaR & backtests", "Stress"])

with t1:
    st.dataframe(tbl("descriptive"))
    st.dataframe(tbl("stationarity"))
    st.dataframe(tbl("dependence"))
    for f in ("overview", "distribution", "acf"):
        fig(f)

with t2:
    st.dataframe(tbl("insample_comparison"))
    st.dataframe(tbl("insample_params"))

with t3:
    f = fcs()
    models = sorted({c.split("__")[0] for c in f.columns})
    sel = st.multiselect("Models", models, default=["EWMA", "GARCH-N", "GJR-t"])
    ann = st.checkbox("Annualise (x sqrt(252))", True)
    if sel:
        d = pd.DataFrame({m: np.sqrt(f[f"{m}__sigma2"] * (C.ANNUAL if ann else 1)) for m in sel})
        st.line_chart(d)
    st.subheader("Average losses (lower is better)")
    st.dataframe(tbl("forecast_summary"))
    st.subheader("Diebold-Mariano vs EWMA (QLIKE)")
    st.dataframe(tbl("dm_vs_EWMA"))
    fig("loss_bars"); fig("dm_heatmap")
    st.subheader("Comparison with India VIX")
    try:
        st.dataframe(tbl("vix_comparison")); fig("vix")
    except Exception:
        pass

with t4:
    v = var()
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Model", sorted(v["model"].unique()), index=0)
    method = c2.selectbox("Method", sorted(v[v.model == model]["method"].unique()))
    level = c3.selectbox("Level", ["99%", "95%"])
    g = v[(v.model == model) & (v.method == method) & (v.level == level)].set_index("date")
    d = pd.DataFrame({"return": g["ret"], "-VaR": -g["VaR"]})
    st.line_chart(d)
    st.write(f"Violations: {int(g['viol'].sum())} of {len(g)} days "
             f"({100 * g['viol'].mean():.2f}% vs {1 if level == '99%' else 5}% expected)")
    bt = tbl("backtest")
    st.dataframe(bt[(bt.level == level)])
    fig("backtest99"); fig("var_violations")

with t5:
    st.dataframe(tbl("loss_by_period"))
    st.dataframe(tbl("viol99_by_period"))
    st.dataframe(tbl("viol95_by_period"))
    st.dataframe(tbl("reaction_days"))
    for k in C.STRESS:
        fig("stress_" + k.split()[0])
