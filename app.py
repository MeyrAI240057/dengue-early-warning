"""Dengue Early-Warning Dashboard for Malaysia (UN SDG 3).

BIT34503 Data Science Project: From Data to Decision.
Run locally:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import core

st.set_page_config(page_title="Dengue Early-Warning Malaysia", page_icon="🦟", layout="wide")

COLORS = {"GREEN": "#2E9E5B", "AMBER": "#E8A33D", "RED": "#D64545",
          "cases": "#0E6E6D", "threshold": "#B93C0A", "ink": "#13233A"}
DATA = Path(__file__).parent / "data" / "master_weekly.csv"


# ---------------------------------------------------------------- data + models (cached)
@st.cache_data
def get_data():
    df = core.load_master(DATA)
    return df, core.build_features(df), core.lag_correlations(df)


@st.cache_resource
def get_models(_m):
    return core.train_and_score(_m)


df, m, lagcorr = get_data()
out = get_models(m)
preds = out["preds"]

# ---------------------------------------------------------------- sidebar filters
st.sidebar.title("🦟 Filters")
model_name = st.sidebar.radio("Prediction model", list(core.MODEL_SPECS), index=0,
                              help="Both models were tuned with GridSearchCV and time-series cross-validation.")
week_options = preds["week_start"].dt.strftime("%Y-%m-%d").tolist()
current = st.sidebar.select_slider("Current week (simulation, 2019–2022)", options=week_options,
                                   value=week_options[-1],
                                   help="Pretend today is this week: KPIs, gauge and alert update to match.")
years = st.sidebar.slider("Fever chart time horizon", 2011, 2022, (2017, 2022))
amber, red = st.sidebar.slider("Alert sensitivity: Amber and Red cut-offs (%)", 5, 95, (40, 70), step=5)
amber, red = amber / 100, red / 100
st.sidebar.caption("Lower cut-offs = earlier warnings and fewer missed outbreaks, but more false alarms.")
st.sidebar.divider()
st.sidebar.caption("Data: OpenDengue V1.3.1 (MOH Malaysia) · Open-Meteo ERA5 weather, 15 state capitals.")

# ---------------------------------------------------------------- current-week values
cur_ts = pd.Timestamp(current)
row = preds.loc[preds["week_start"] == cur_ts].iloc[0]
prev = df.loc[df["week_start"] == cur_ts - pd.Timedelta(days=7), "cases"]
p = float(row[model_name])
level = core.alert_level(p, amber, red)
target_week = (cur_ts + pd.Timedelta(days=7 * core.HORIZON)).strftime("%d %b %Y")

# ---------------------------------------------------------------- header + prescriptive banner
st.title("Dengue Early-Warning System · Malaysia")
st.caption("UN SDG 3 · Good Health and Well-being — forecasting outbreak risk two weeks ahead "
           "from case history and lagged weather.")

label, headline, actions = core.PROTOCOLS[level]
banner = (f"**{level} ALERT · {label}** — {p:.0%} probability that cases exceed the endemic threshold "
          f"in the week of {target_week}. Protocol: **{headline}**.")
{"GREEN": st.success, "AMBER": st.warning, "RED": st.error}[level](banner)

# ---------------------------------------------------------------- KPI cards
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active region", "Malaysia", "National, 15 states", delta_color="off")
k2.metric("Cases this week", f"{row['cases']:,.0f}",
          f"{row['cases'] - prev.iloc[0]:+,.0f} vs last week" if len(prev) else None, delta_color="inverse")
k3.metric("Historical baseline", f"{row['threshold']:,.0f}", "mean + 1 SD, previous 52 weeks", delta_color="off")
k4.metric("Outbreak risk in 2 weeks", f"{p:.0%}", model_name, delta_color="off")
k5.metric("Alert level", level, headline, delta_color="off")

# ---------------------------------------------------------------- fever chart + gauge
left, right = st.columns([2.2, 1])
with left:
    st.subheader("Fever chart")
    view = df[(df["week_start"].dt.year >= years[0]) & (df["week_start"].dt.year <= years[1])]
    pv = preds[(preds["week_start"].dt.year >= years[0]) & (preds["week_start"].dt.year <= years[1])]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=view["week_start"], y=view["cases"], name="Weekly cases",
                             line=dict(color=COLORS["cases"], width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view["week_start"], y=view["threshold"], name="Endemic threshold",
                             line=dict(color=COLORS["threshold"], width=2, dash="dash")), row=1, col=1)
    hot = view[view["outbreak"] == 1]
    fig.add_trace(go.Scatter(x=hot["week_start"], y=hot["cases"], mode="markers", name="Above threshold",
                             marker=dict(color=COLORS["RED"], size=6)), row=1, col=1)
    if len(pv):
        fig.add_hrect(y0=amber, y1=red, fillcolor=COLORS["AMBER"], opacity=0.15, line_width=0, row=2, col=1)
        fig.add_hrect(y0=red, y1=1, fillcolor=COLORS["RED"], opacity=0.15, line_width=0, row=2, col=1)
        fig.add_trace(go.Scatter(x=pv["week_start"], y=pv[model_name], name="Outbreak probability (2 weeks ahead)",
                                 line=dict(color=COLORS["ink"], width=2)), row=2, col=1)
    if view["week_start"].min() <= cur_ts <= view["week_start"].max():
        for r in (1, 2):
            fig.add_vline(x=cur_ts, line=dict(color="#64748B", width=1.5, dash="dot"), row=r, col=1)
    fig.update_yaxes(title_text="Cases / week", row=1, col=1)
    fig.update_yaxes(title_text="Risk", range=[0, 1], tickformat=".0%", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Model probabilities are shown for 2019–2022 only: these weeks were never seen in training.")

with right:
    st.subheader("Early-warning risk gauge")
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 48}},
        title={"text": f"{level} · {label}", "font": {"size": 20, "color": COLORS[level]}},
        gauge={"axis": {"range": [0, 100], "ticksuffix": "%"},
               "bar": {"color": COLORS["ink"], "thickness": 0.25},
               "steps": [{"range": [0, amber * 100], "color": COLORS["GREEN"]},
                         {"range": [amber * 100, red * 100], "color": COLORS["AMBER"]},
                         {"range": [red * 100, 100], "color": COLORS["RED"]}],
               "threshold": {"line": {"color": COLORS["ink"], "width": 4}, "value": p * 100}}))
    gauge.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
    st.plotly_chart(gauge, use_container_width=True)

    st.markdown(f"**Action protocol: {headline}**")
    for a in actions:
        st.markdown(f"- {a}")

# ---------------------------------------------------------------- tabs
tab_diag, tab_model, tab_data = st.tabs(["🔍 Diagnostics", "📈 Model performance", "🗂️ Data"])

with tab_diag:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Lagged correlation: weather vs log(cases)**")
        lc = lagcorr.reset_index().melt(id_vars="lag_weeks", var_name="variable", value_name="r")
        lc["variable"] = lc["variable"].map({"rain_mm": "Rainfall", "temp_c": "Temperature", "rh_pct": "Humidity"})
        f = px.line(lc, x="lag_weeks", y="r", color="variable", markers=True,
                    color_discrete_map={"Rainfall": COLORS["cases"], "Temperature": COLORS["threshold"],
                                        "Humidity": "#64748B"})
        f.add_hline(y=0, line_color="#94A3B8")
        f.update_layout(height=380, xaxis_title="Lag (weeks before cases)", yaxis_title="Pearson r",
                        margin=dict(l=10, r=10, t=10, b=10), legend_title=None)
        st.plotly_chart(f, use_container_width=True)
        st.caption("Rainfall peaks at a 6–7 week lag (breeding + incubation). Temperature has the strongest link.")
    with c2:
        st.markdown("**Correlation heatmap**")
        cols = ["log_cases", "rain_mm", "rain_lag2", "rain_lag4", "rain_lag6", "temp_c", "temp_lag2",
                "temp_lag6", "rh_pct", "rh_lag2"]
        corr = m[cols].corr().round(2)
        h = go.Figure(go.Heatmap(z=corr.values, x=cols, y=cols, colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
                                 text=corr.values, texttemplate="%{text}"))
        h.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(h, use_container_width=True)

    st.markdown("**Scatter with OLS trendline**")
    driver = st.selectbox("Weather driver", ["rain_lag6", "rain_lag4", "rain_lag2", "temp_lag6", "temp_lag2", "rh_lag2"])
    sc = m[[driver, "log_cases"]].dropna()
    slope, intercept = np.polyfit(sc[driver], sc["log_cases"], 1)
    xs = np.linspace(sc[driver].min(), sc[driver].max(), 50)
    s = go.Figure()
    s.add_trace(go.Scatter(x=sc[driver], y=sc["log_cases"], mode="markers", name="Weeks",
                           marker=dict(color=COLORS["cases"], size=6, opacity=0.45)))
    s.add_trace(go.Scatter(x=xs, y=intercept + slope * xs, name=f"OLS fit (slope {slope:.4f})",
                           line=dict(color=COLORS["threshold"], width=3)))
    s.update_layout(height=360, xaxis_title=driver, yaxis_title="log(cases + 1)",
                    margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(s, use_container_width=True)
    st.caption(f"Pearson r = {sc[driver].corr(sc['log_cases']):.3f} over {len(sc)} weeks.")

with tab_model:
    res = out["results"][model_name]
    mt = core.metrics_at(preds, model_name, amber)
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("ROC-AUC (test 2019–2022)", f"{res['auc']:.3f}", "target > 0.80", delta_color="off")
    a2.metric("Precision at Amber cut-off", f"{mt['precision']:.2f}")
    a3.metric("Recall at Amber cut-off", f"{mt['recall']:.2f}")
    a4.metric("Train / test weeks", f"{out['n_train']} / {out['n_test']}")

    c1, c2, c3 = st.columns(3)
    with c1:
        roc = go.Figure()
        for name, r in out["results"].items():
            roc.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], name=f"{name} ({r['auc']:.3f})"))
        roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#94A3B8"), name="Chance"))
        roc.update_layout(height=360, title="ROC curve", xaxis_title="False-positive rate",
                          yaxis_title="True-positive rate", margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(roc, use_container_width=True)
    with c2:
        cm = px.imshow(mt["cm"], text_auto=True, color_continuous_scale="Blues",
                       x=["Predicted normal", "Predicted outbreak"], y=["Actual normal", "Actual outbreak"])
        cm.update_layout(height=360, title=f"Confusion matrix (alert if p ≥ {amber:.0%})",
                         coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(cm, use_container_width=True)
    with c3:
        imp = res["importance"]
        fi = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=COLORS["cases"]))
        fi.update_layout(height=360, title="Feature importance" if model_name == "Random Forest"
                         else "Feature weight (|standardised coefficient|)", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fi, use_container_width=True)

    ab = out["ablation"]
    st.info(f"**Ablation test (Logistic Regression):** case history only AUC = {ab['case_only']:.3f}; "
            f"case history + lagged weather AUC = {ab['with_weather']:.3f}. At national level, weather adds little "
            f"beyond recent case trends; local (state-level) weather effects are diluted by averaging.")
    st.caption("Move the Amber cut-off in the sidebar to see the precision–recall trade-off: "
               "a lower cut-off catches more outbreaks (higher recall) at the cost of more false alarms.")

with tab_data:
    st.markdown("**Harmonised weekly master dataset** (dengue cases joined with case-weighted weather on Year-Week)")
    show = df[["week_start", "cases", "threshold", "outbreak", "rain_mm", "temp_c", "rh_pct"]].copy()
    show["week_start"] = show["week_start"].dt.date
    st.dataframe(show, use_container_width=True, height=380)
    st.download_button("Download master_weekly.csv", show.to_csv(index=False), "master_weekly.csv", "text/csv")
    st.markdown("""
| Dataset | Source | Granularity |
|---|---|---|
| Dengue cases | OpenDengue V1.3.1, compiled from MOH Malaysia (Clarke et al., *Scientific Data*, 2024) | Weekly national 2011–2022 |
| Weather | Open-Meteo Historical API (ERA5): rainfall, temperature, humidity | Daily, 15 state capitals, aggregated to Sun–Sat weeks, weighted by each state's share of cases |
""")
