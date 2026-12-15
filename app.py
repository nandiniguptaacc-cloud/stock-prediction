import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Stock Forecaster", layout="wide")

TICKERS = {
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "Reliance": "RELIANCE.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Wipro": "WIPRO.NS",
}


# ---------- 1. Data ----------
@st.cache_data(ttl=3600)
def load_data(ticker, years):
    df = yf.download(ticker, period=f"{years}y", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


# ---------- 2. Features ----------
def compute_rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def make_features(df):
    close = df["Close"]
    ret = close.pct_change()
    feats = pd.DataFrame(index=df.index)
    feats["close"] = close
    for lag in range(1, 6):
        feats[f"ret_lag{lag}"] = ret.shift(lag - 1)
    feats["ma_ratio_10"] = close / close.rolling(10).mean()
    feats["ma_ratio_50"] = close / close.rolling(50).mean()
    feats["rsi"] = compute_rsi(close)
    feats["vol_10"] = ret.rolling(10).std()
    feats["target"] = ret.shift(-1)
    return feats


# ---------- 3. Modeling ----------
def evaluate(name, close, true_ret, pred_ret):
    actual = close * (1 + true_ret)
    pred = close * (1 + pred_ret)
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mae = float(mean_absolute_error(actual, pred))
    return {"Model": name, "RMSE": round(rmse, 2), "MAE": round(mae, 2)}, pred


@st.cache_data(ttl=3600)
def run_models(ticker, years):
    df = load_data(ticker, years)
    feats = make_features(df)
    feature_cols = [c for c in feats.columns if c not in ("close", "target")]

    latest_row = feats.iloc[[-1]].dropna(subset=feature_cols)
    data = feats.dropna()

    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
    }

    results, preds = [], {}
    base_row, base_pred = evaluate(
        "Baseline (tomorrow = today)", test["close"], test["target"],
        pd.Series(0.0, index=test.index),
    )
    results.append(base_row)
    preds["Baseline (tomorrow = today)"] = base_pred

    next_day = {}
    for name, model in models.items():
        model.fit(train[feature_cols], train["target"])
        pred_ret = pd.Series(model.predict(test[feature_cols]), index=test.index)
        row, pred_price = evaluate(name, test["close"], test["target"], pred_ret)
        results.append(row)
        preds[name] = pred_price
        if not latest_row.empty:
            r = float(model.predict(latest_row[feature_cols])[0])
            next_day[name] = float(latest_row["close"].iloc[0]) * (1 + r)

    actual_next = test["close"] * (1 + test["target"])
    return df, pd.DataFrame(results), preds, actual_next, next_day


# ---------- 4. App screen ----------
st.title("Stock Price Forecaster")
st.caption("Learning project. Not financial advice.")

with st.sidebar:
    name = st.selectbox("Stock", list(TICKERS.keys()))
    years = st.slider("Years of history", 2, 10, 5)

ticker = TICKERS[name]

try:
    df, results, preds, actual_next, next_day = run_models(ticker, years)
except Exception as e:
    st.error(f"Could not load data for {ticker}: {e}")
    st.stop()

if df.empty:
    st.warning("No data returned. Try another stock or check your internet.")
    st.stop()

st.subheader(f"{name} closing price")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close"))
fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(50).mean(), name="50-day MA"))
fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(200).mean(), name="200-day MA"))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Model comparison (test set = latest 20% of data)")
st.dataframe(results, hide_index=True)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=actual_next.index, y=actual_next, name="Actual next-day close"))
for model_name, p in preds.items():
    fig2.add_trace(go.Scatter(x=p.index, y=p, name=model_name, opacity=0.8))
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Next trading day forecast")
last_close = float(df["Close"].iloc[-1])
st.write(f"Last close: **{last_close:,.2f}**")
if next_day:
    st.dataframe(
        pd.DataFrame({
            "Model": list(next_day.keys()),
            "Predicted next close": [round(v, 2) for v in next_day.values()],
        }),
        hide_index=True,
    )