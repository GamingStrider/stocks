# app.py
import datetime as dt
import pandas as pd
import streamlit as st
from marketmate_lab import RULES, HOLDOUT_START, load, backtest, summarize, select

st.set_page_config(page_title="MarketMate Lab", layout="wide")
st.title("MarketMate Lab")
st.caption("Personal paper-trading research. Not investment advice. Results are untested until you verify them.")

tickers = pd.read_csv("universe.csv")["ticker"].tolist()

@st.cache_data(ttl=60 * 60 * 12, show_spinner="Running backtest (first load takes a few minutes)...")
def run_backtest():
    op, cl, vol = load(tickers, "2015-01-01")
    stocks = [t for t in tickers if t in cl.columns]
    return backtest(op, cl, vol, stocks)

@st.cache_data(ttl=60 * 60 * 6, show_spinner="Fetching latest prices...")
def todays_picks():
    start = (dt.date.today() - dt.timedelta(days=700)).isoformat()
    op, cl, vol = load(tickers, start)
    stocks = [t for t in tickers if t in cl.columns]
    i = len(cl.index) - 1
    return cl.index[i].date(), select(cl, vol, i, stocks)

st.subheader(f"Rule version: {RULES.version}")

df = run_backtest()
hold = pd.Timestamp(HOLDOUT_START).date()

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Development period (before holdout)**")
    st.write(summarize(df[df.signal_date < hold]))
with c2:
    st.markdown(f"**Holdout period (from {HOLDOUT_START})**")
    st.write(summarize(df[df.signal_date >= hold]))

st.markdown("**All backtest periods**")
st.dataframe(df)

st.subheader("Latest picks")
signal_date, picks = todays_picks()
st.write(f"Signal date: {signal_date}. Planned entry: next session open.")
st.dataframe(picks.round(4).rename("momentum").to_frame())
