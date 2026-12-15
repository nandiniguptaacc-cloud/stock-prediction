# Stock Price Forecaster

A Streamlit app that fetches NSE stock data with `yfinance`, engineers technical features,
and compares Linear Regression and Random Forest against a naive baseline using a
time-based train/test split.

> For learning only. Not financial advice.

## Features
- Live data from Yahoo Finance (TCS, Infosys, Reliance, HDFC Bank, Wipro)
- Price chart with 50 and 200-day moving averages
- Features: lagged returns, MA ratios, RSI, rolling volatility
- Predicts next-day return, converted to a price
- Time-based split (no future data leakage)
- RMSE / MAE comparison against a "tomorrow = today" baseline

## Run locally
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Results
Add your table and a screenshot here after running (copy the numbers from the app).

| Model | RMSE | MAE |
|-------|------|-----|
| Baseline | | |
| Linear Regression | | |
| Random Forest | | |

## What I learned
- Why time-series data must be split by time, not randomly
- Why beating a naive baseline is hard for stock prices
- Feature engineering with technical indicators

## Deploy
Push to GitHub, then deploy on Streamlit Community Cloud (share.streamlit.io) by selecting this repo and `app.py`.

## Screenshots

![App screenshot](screenshot.png)
![App screenshot](screenshot2.png)
![App screenshot](screenshot3.png)
![App screenshot](screenshot4.png)
![App screenshot](screenshot5.png)


