import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# ----------------------------- CONFIG -----------------------------
st.set_page_config(
    page_title="SEMICON INTEL — Economic Intelligence Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = Path(__file__).parent / "data" / "semiconductor_inflation_master_dataset.csv"
TARGET = "PPI_Inflation_YoY_pct"
PPI_LEVEL = "PCU3344133441"
SURGE_THRESHOLD = 2.3223
RAW = {"Copper": "PCOPPUSDM", "Aluminium": "PALUMUSDM", "Nickel": "PNICKUSDM"}
FEATURES = [
    "PPI_Inflation_YoY_pct", "PCU3344133441", "PCOPPUSDM",
    "PALUMUSDM", "PNICKUSDM", "CAPUTLG3344S", "IPG3344S"
]
HORIZON_MODELS = {
    1: "Random Forest",
    2: "XGBoost",
    3: "Random Forest",
    4: "Persistence",
    5: "XGBoost",
    6: "XGBoost"
}

# ----------------------------- STYLE -----------------------------
st.markdown("""
<style>
    .stApp {background: #f5f7fb;}
    .block-container {padding-top: 1.3rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: white; padding: 15px 18px; border-radius: 12px;
        border: 1px solid #e7ebf2; box-shadow: 0 2px 8px rgba(20,35,60,.04);
    }
    div[data-testid="stSidebar"] {background: #101c32;}
    div[data-testid="stSidebar"] * {color: #f3f6fc;}
    .hero {background: linear-gradient(110deg,#101c32,#203b62);
        color:white; padding:25px 30px; border-radius:16px; margin-bottom:18px;}
    .hero h1 {color:white; margin:0; font-size:2rem;}
    .hero p {color:#d9e4f5; margin:.4rem 0 0 0;}
    .note {background:#fff8e8; border-left:4px solid #d9a62e;
        padding:12px 15px; border-radius:7px; color:#443719;}
</style>
""", unsafe_allow_html=True)

# ----------------------------- DATA -----------------------------
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    d = pd.read_csv(DATA_PATH)
    d["observation_date"] = pd.to_datetime(d["observation_date"])
    d = d.sort_values("observation_date").drop_duplicates("observation_date")
    d = d.set_index("observation_date").asfreq("MS")
    for c in FEATURES + [PPI_LEVEL]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d

def make_estimator(name):
    if name == "Random Forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=300, max_depth=5, min_samples_leaf=4,
                max_features=0.8, random_state=42, n_jobs=-1
            ))
        ])
    if name == "XGBoost":
        if not HAS_XGB:
            raise RuntimeError("Install xgboost to run the selected XGBoost models.")
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(
                n_estimators=300, max_depth=2, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=1, reg_lambda=5,
                objective="reg:squarederror", random_state=42, n_jobs=-1
            ))
        ])
    if name == "Ridge":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10))
        ])
    raise ValueError(name)

@st.cache_data(show_spinner="Training the six horizon-specific forecasting models...")
def run_forecast(data, refresh_key=0):
    d = data.copy()
    d = d.dropna(subset=[TARGET])
    origin = d[TARGET].dropna().index.max()
    feature_cols = [c for c in FEATURES if c in d.columns]
    current_x = d.loc[[origin], feature_cols].replace([np.inf, -np.inf], np.nan)

    rows, calibration = [], []
    for h in range(1, 7):
        ycol = f"Target_H{h}"
        work = d[feature_cols].copy()
        work[ycol] = d[TARGET].shift(-h)
        work = work.dropna(subset=[ycol])
        name = HORIZON_MODELS[h]

        # Validation residual calibration: train through Dec-2016,
        # validate on Jul-2017 to Dec-2019, matching notebook split.
        train = work.loc[: "2016-12-01"]
        val = work.loc["2017-07-01":"2019-12-01"]
        val_resid = np.array([])
        if len(train) >= 30 and len(val) >= 3:
            if name == "Persistence":
                val_pred = val[TARGET].to_numpy()
            else:
                vm = make_estimator(name)
                vm.fit(train[feature_cols], train[ycol])
                val_pred = vm.predict(val[feature_cols])
            val_resid = val[ycol].to_numpy() - val_pred

        # Refit on all known origin-target pairs (no future target leakage).
        fit_data = work.loc[work.index < origin]
        if name == "Persistence":
            pred = float(d.loc[origin, TARGET])
        else:
            model = make_estimator(name)
            model.fit(fit_data[feature_cols], fit_data[ycol])
            pred = float(model.predict(current_x)[0])

        if len(val_resid):
            q80 = float(np.quantile(np.abs(val_resid), .80))
            q95 = float(np.quantile(np.abs(val_resid), .95))
        else:
            q80, q95 = np.nan, np.nan

        date = origin + pd.DateOffset(months=h)
        rows.append({
            "Forecast_Date": date, "Horizon": f"H{h}",
            "Selected_Model": name, "Forecast": pred,
            "Lower_80": pred-q80 if np.isfinite(q80) else np.nan,
            "Upper_80": pred+q80 if np.isfinite(q80) else np.nan,
            "Lower_95": pred-q95 if np.isfinite(q95) else np.nan,
            "Upper_95": pred+q95 if np.isfinite(q95) else np.nan,
            "Training_Rows": len(fit_data)
        })
        calibration.append({"Horizon":f"H{h}", "Model":name,
                            "Validation_Observations":len(val_resid),
                            "Validation_MAE":float(np.mean(np.abs(val_resid))) if len(val_resid) else np.nan})
    forecast = pd.DataFrame(rows)
    return origin, forecast, pd.DataFrame(calibration)

def forecast_commodities(d, steps=6):
    """
    Pure NumPy damped-trend Holt forecast for copper, aluminium and nickel.
    Uses a small grid search over alpha, beta and damping phi.
    This removes the statsmodels compiled-DLL dependency.
    """
    out = {}

    for name, col in RAW.items():
        if col not in d.columns:
            continue

        series = d[col].dropna().astype(float)
        if len(series) < 24:
            continue

        y = series.to_numpy(dtype=float)

        # Grid search parameters against one-step-ahead in-sample errors.
        best_sse = np.inf
        best_params = None

        for alpha in np.arange(0.2, 0.91, 0.1):
            for beta in np.arange(0.1, 0.51, 0.1):
                for phi in (0.80, 0.85, 0.90, 0.95, 0.98):
                    level = float(y[0])
                    trend = float(y[1] - y[0])
                    errors = []

                    for actual in y[1:]:
                        one_step = level + phi * trend
                        errors.append(float(actual - one_step))

                        new_level = alpha * actual + (1.0 - alpha) * one_step
                        new_trend = beta * (new_level - level) + (1.0 - beta) * phi * trend
                        level, trend = new_level, new_trend

                    sse = float(np.sum(np.square(errors)))
                    if sse < best_sse:
                        best_sse = sse
                        best_params = (float(alpha), float(beta), float(phi))

        alpha, beta, phi = best_params

        # Refit the selected smoothing parameters over the full observed series.
        level = float(y[0])
        trend = float(y[1] - y[0])

        for actual in y[1:]:
            one_step = level + phi * trend
            new_level = alpha * actual + (1.0 - alpha) * one_step
            new_trend = beta * (new_level - level) + (1.0 - beta) * phi * trend
            level, trend = new_level, new_trend

        # Damped-trend multi-step forecast.
        forecasts = []
        for h in range(1, steps + 1):
            damped_factor = sum(phi ** j for j in range(1, h + 1))
            forecasts.append(level + damped_factor * trend)

        future_dates = pd.date_range(
            start=series.index[-1] + pd.DateOffset(months=1),
            periods=steps,
            freq="MS"
        )

        out[name] = {
            "last": float(series.iloc[-1]),
            "dates": future_dates,
            "values": np.asarray(forecasts, dtype=float)
        }

    return out


def surge_table(d, forecast):
    hist = d[TARGET].dropna()
    combined = hist.copy()
    for _, r in forecast.iterrows():
        combined.loc[r["Forecast_Date"]] = r["Forecast"]
    rows = []
    for _, r in forecast.iterrows():
        dt = r["Forecast_Date"]
        prev = dt - pd.DateOffset(months=3)
        mom = float(combined.loc[dt] - combined.loc[prev]) if prev in combined.index else np.nan
        rows.append({"Month":dt, "Forecast YoY inflation (%)":r["Forecast"],
                     "3-month momentum (pp)":mom,
                     "Threshold (pp)":SURGE_THRESHOLD,
                     "Signal":"POTENTIAL SURGE" if np.isfinite(mom) and mom>SURGE_THRESHOLD else "No threshold signal"})
    return pd.DataFrame(rows)

# ----------------------------- SIDEBAR -----------------------------
st.sidebar.title(" Scenario controls")
st.sidebar.caption("Change device price and assumed bill-of-materials exposure.")
device_type = st.sidebar.selectbox("Device type", ["Smartphone", "Laptop", "Tablet", "Custom smart device"])
base_price = st.sidebar.number_input("Base device price (₹)", min_value=1000, max_value=500000, value=30000, step=1000)
st.sidebar.markdown("**Estimated BOM shares**")
copper_share = st.sidebar.slider("Copper share (%)", 0.0, 20.0, 4.0, .5) / 100
al_share = st.sidebar.slider("Aluminium share (%)", 0.0, 20.0, 3.0, .5) / 100
nickel_share = st.sidebar.slider("Nickel share (%)", 0.0, 20.0, 2.0, .5) / 100
ppi_share = st.sidebar.slider("Semiconductor PPI-linked share (%)", 0.0, 50.0, 15.0, 1.0) / 100
pass_through = st.sidebar.slider("Cost pass-through to selling price (%)", 0, 100, 50, 5) / 100
st.sidebar.caption("BOM shares and pass-through are user assumptions, not measured product-specific data.")

# ----------------------------- HEADER -----------------------------
st.markdown("""
<div class="hero">
<h1>SEMICON INTEL — Economic Intelligence Platform</h1>
<p>FRED-driven PPI inflation forecasting • commodity scenarios • surge warnings • device cost illustration</p>
</div>
""", unsafe_allow_html=True)

try:
    data = load_data()
    origin, forecast, calibration = run_forecast(data)
    commodities = forecast_commodities(data)
    surge = surge_table(data, forecast)
except Exception as e:
    st.error(f"Dashboard could not initialise: {e}")
    st.stop()

latest_infl = float(data[TARGET].dropna().iloc[-1])
latest_date = data[TARGET].dropna().index[-1]
forecast_end = forecast.iloc[-1]["Forecast_Date"]
latest_ppi = float(data[PPI_LEVEL].dropna().iloc[-1])

# ----------------------------- TOP METRICS -----------------------------
m1,m2,m3,m4 = st.columns(4)
m1.metric("Latest observed PPI inflation", f"{latest_infl:.2f}%", help=f"Observed through {latest_date:%b %Y}")
m2.metric("Forecast origin", f"{origin:%b %Y}")
m3.metric("Forecast horizon", "6 months")
m4.metric("Surge threshold", f"{SURGE_THRESHOLD:.2f} pp")

st.caption(f"Dataset: {data.index.min():%b %Y} – {latest_date:%b %Y} • {len(data.dropna(subset=[TARGET]))} monthly target observations • forecast through {forecast_end:%b %Y}")

# ----------------------------- TABS -----------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    " Inflation Forecast", " Device Cost Scenario",
    " Surge Detection", " Commodity Outlook", " Research & Model Evidence"
])

with tab1:
    st.subheader("Six-month direct PPI inflation forecast")
    st.write("Each horizon uses the model selected in the notebook's chronological validation experiment. H4 uses the persistence benchmark.")
    hist = data[TARGET].dropna().tail(60)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines", name="Historical actual", line=dict(color="#315f9b",width=3)))
    fig.add_trace(go.Scatter(x=forecast["Forecast_Date"], y=forecast["Forecast"], mode="lines+markers", name="Direct forecast", line=dict(color="#d49b24",width=3,dash="dash"), marker=dict(size=9)))
    if forecast["Lower_95"].notna().any():
        fig.add_trace(go.Scatter(x=forecast["Forecast_Date"], y=forecast["Upper_95"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=forecast["Forecast_Date"], y=forecast["Lower_95"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(212,155,36,.15)", name="Empirical 95% range"))
    fig.update_layout(height=440, template="plotly_white", yaxis_title="YoY PPI inflation (%)", xaxis_title="Month", hovermode="x unified", legend=dict(orientation="h",y=1.12))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Horizon-by-horizon predictions**")
    show = forecast.copy()
    show["Forecast_Date"] = show["Forecast_Date"].dt.strftime("%b %Y")
    show["Forecast"] = show["Forecast"].map(lambda x:f"{x:.2f}%")
    show["95% lower"] = forecast["Lower_95"].map(lambda x:f"{x:.2f}%" if pd.notna(x) else "N/A")
    show["95% upper"] = forecast["Upper_95"].map(lambda x:f"{x:.2f}%" if pd.notna(x) else "N/A")
    st.dataframe(show[["Horizon","Forecast_Date","Selected_Model","Forecast","95% lower","95% upper"]],use_container_width=True,hide_index=True)
    st.info("Forecasts are direct horizon-specific estimates, not a recursively generated smooth path. Prediction ranges reuse historical validation residuals and may under-cover during structural breaks.")

with tab2:
    st.subheader(f"Illustrative {device_type.lower()} cost pass-through")
    weights = {"Copper":copper_share,"Aluminium":al_share,"Nickel":nickel_share}
    ppi_series = data[PPI_LEVEL].dropna()
    rows=[]
    for i, r in forecast.iterrows():
        dt = r["Forecast_Date"]
        weighted_pressure = 0.0
        covered = 0.0
        details = {}
        for mat, share in weights.items():
            if mat in commodities and share > 0:
                start = commodities[mat]["last"]
                future = float(commodities[mat]["values"][i])
                chg = (future/start-1)*100
                weighted_pressure += share*chg
                covered += share
                details[mat] = chg
        prev_year = dt - pd.DateOffset(months=12)
        if prev_year in ppi_series.index and latest_ppi != 0:
            projected_ppi_level = float(ppi_series.loc[prev_year])*(1+r["Forecast"]/100)
            ppi_change = (projected_ppi_level/latest_ppi-1)*100
            weighted_pressure += ppi_share*ppi_change
            covered += ppi_share
        else:
            ppi_change = np.nan
        adj_pct = pass_through*weighted_pressure
        est_price = base_price*(1+adj_pct/100)
        rows.append({"Month":dt,"Weighted input-cost pressure (%)":weighted_pressure,
                     "Illustrative price change (%)":adj_pct,
                     "Illustrative device price (₹)":est_price,
                     "BOM share represented (%)":covered*100})
    scenario=pd.DataFrame(rows)
    last=scenario.iloc[-1]
    c1,c2,c3=st.columns(3)
    c1.metric("Base device price",f"₹{base_price:,.0f}")
    c2.metric("Illustrative price at H6",f"₹{last['Illustrative device price (₹)']:,.0f}",f"{last['Illustrative price change (%)']:+.2f}%")
    c3.metric("BOM share represented",f"{last['BOM share represented (%)']:.1f}%")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=scenario["Month"],y=scenario["Illustrative device price (₹)"],mode="lines+markers",name="Scenario price",line=dict(color="#d49b24",width=3)))
    fig.add_hline(y=base_price,line_dash="dash",line_color="#315f9b",annotation_text="Base price")
    fig.update_layout(template="plotly_white",height=370,yaxis_title="Illustrative price (₹)",xaxis_title="Forecast month")
    st.plotly_chart(fig,use_container_width=True)
    show=scenario.copy()
    show["Month"]=show["Month"].dt.strftime("%b %Y")
    st.dataframe(show.style.format({"Weighted input-cost pressure (%)":"{:+.2f}","Illustrative price change (%)":"{:+.2f}","Illustrative device price (₹)":"₹{:,.0f}","BOM share represented (%)":"{:.1f}"}),use_container_width=True,hide_index=True)
    st.markdown('<div class="note"><b>Important:</b> This is a sensitivity illustration, not a trained smartphone/laptop retail-price prediction. BOM shares and pass-through are assumptions supplied by the user; the research dataset predicts semiconductor-sector producer-price inflation, not consumer device prices.</div>',unsafe_allow_html=True)

with tab3:
    st.subheader("Threshold-based inflation surge warning")
    st.write("Surge is defined as a three-month increase in YoY PPI inflation exceeding the 95th percentile of positive momentum observed through December 2016.")
    latest_mom=float((data[TARGET].dropna().iloc[-1] - data[TARGET].dropna().iloc[-4])) if len(data[TARGET].dropna())>=4 else np.nan
    a,b,c=st.columns(3)
    a.metric("Historical threshold","2.3223 pp")
    b.metric("Latest observed 3M momentum",f"{latest_mom:.2f} pp")
    bval="Above threshold" if latest_mom>SURGE_THRESHOLD else "Below threshold"
    c.metric("Latest observed signal",bval)
    hist_surge=data[[TARGET]].dropna().copy()
    hist_surge["Momentum_3M"]=hist_surge[TARGET].diff(3)
    hist_surge["Signal"]=hist_surge["Momentum_3M"]>SURGE_THRESHOLD
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=hist_surge.index,y=hist_surge["Momentum_3M"],mode="lines",name="Observed 3M momentum",line=dict(color="#315f9b",width=2)))
    fig.add_hline(y=SURGE_THRESHOLD,line_dash="dash",line_color="#d34b4b",annotation_text="95th percentile threshold")
    flagged=hist_surge[hist_surge["Signal"]]
    fig.add_trace(go.Scatter(x=flagged.index,y=flagged["Momentum_3M"],mode="markers",name="Historical surge month",marker=dict(color="#d34b4b",size=8)))
    fig.update_layout(template="plotly_white",height=390,xaxis_title="Month",yaxis_title="3-month momentum (percentage points)")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("**Forecast-based warning signals**")
    st.dataframe(surge.assign(Month=surge["Month"].dt.strftime("%b %Y")).drop(columns=["Month"],errors="ignore"),use_container_width=True,hide_index=True)
    st.caption("This is a threshold rule, not a trained binary classifier. It flags acceleration, not necessarily a high inflation level. Consecutive flagged months may belong to one episode.")

with tab4:
    st.subheader("Raw-material price outlook")
    st.caption("Damped-trend Holt exponential smoothing, matching the notebook's supplementary commodity forecasting step.")
    fig=go.Figure()
    for mat, obj in commodities.items():
        s=data[RAW[mat]].dropna().tail(36)
        fig.add_trace(go.Scatter(x=s.index,y=s.values,mode="lines",name=f"{mat} history"))
        fig.add_trace(go.Scatter(x=obj["dates"],y=obj["values"],mode="lines+markers",name=f"{mat} forecast",line=dict(dash="dash")))
    fig.update_layout(template="plotly_white",height=430,xaxis_title="Month",yaxis_title="Original FRED units",hovermode="x unified")
    st.plotly_chart(fig,use_container_width=True)
    cards=st.columns(3)
    for col,(mat,obj) in zip(cards,commodities.items()):
        pct=(obj["values"][-1]/obj["last"]-1)*100
        col.metric(f"{mat} (H6)",f"{obj['values'][-1]:,.2f}",f"{pct:+.2f}%")
    st.caption("Commodity forecasts are auxiliary scenario inputs. They are not direct predictions of semiconductor PPI.")

with tab5:
    st.subheader("Research evidence and limitations")
    st.markdown("""
    **Research pipeline**
    1. Six monthly FRED indicators are merged into a master dataset.
    2. Direct targets H1–H6 are created by shifting observed YoY PPI inflation.
    3. Candidate models are evaluated chronologically; the selected model differs by horizon.
    4. Final models are refitted using all historical origin/target pairs observable at the forecast origin.
    5. A historical 95th-percentile momentum threshold produces surge warnings.
    """)
    st.markdown("**Notebook-selected model by horizon**")
    st.dataframe(pd.DataFrame([{"Horizon":f"H{h}","Selected model":HORIZON_MODELS[h]} for h in range(1,7)]),use_container_width=True,hide_index=True)
    st.markdown("**Validation residual calibration (2017–2019 chronological window)**")
    st.dataframe(calibration,use_container_width=True,hide_index=True)
    st.markdown("""
    **Important limitations**
    - The dataset currently ends at September 2026; forecasts therefore begin in October 2026. Refresh the FRED data before presenting this as a live current forecast.
    - Sudden 2025–26 structural changes were difficult to predict; uncertainty ranges may under-cover extreme shocks.
    - Direct H1–H6 estimates are independent horizon forecasts and need not form a smooth path.
    - Device price output is an illustrative pass-through scenario, not a validated retail-price model.
    - Forecast intervals are based on a relatively small historical validation period and are not guaranteed coverage.
    """)
    st.markdown("**Download outputs**")
    export=forecast.copy()
    export["Forecast_Date"]=export["Forecast_Date"].dt.strftime("%Y-%m-%d")
    st.download_button("Download six-month forecast CSV",export.to_csv(index=False).encode(), "six_month_ppi_forecast.csv","text/csv")
    st.download_button("Download surge-warning CSV",surge.to_csv(index=False).encode(), "surge_warning.csv","text/csv")

st.divider()
st.caption("Academic demonstration dashboard • Source: supplied FRED master dataset and research notebook methodology • Currency: INR • PPI = Producer Price Index")
