# marketmate_lab.py  -  MarketMate starter: frozen momentum rules, backtest, live log
# Usage:  python marketmate_lab.py backtest
#         python marketmate_lab.py live        (run once per rebalance period)
import os, sys, csv, datetime as dt
from dataclasses import dataclass
import numpy as np
import pandas as pd
import yfinance as yf

@dataclass(frozen=True)
class Rules:
    version: str = "v1.0-mom12-1"
    lookback: int = 252                 # ~12 months of trading days
    skip: int = 21                      # skip the most recent ~1 month
    top_n: int = 10                     # equal-weight holdings
    rebalance: int = 21                 # trading days between rebalances
    liquidity_window: int = 20          # days averaged for traded value
    min_traded_value: float = 1e7       # Rs 1 crore average daily traded value
    cost_per_side: float = 0.0020       # ASSUMPTION: verify current brokerage + statutory charges
    benchmark: str = "^NSEI"            # Nifty 50

RULES = Rules()                         # frozen: do not edit after looking at holdout results
HOLDOUT_START = "2023-01-01"            # never tune rules against this period

def load(tickers, start, end=None, rules=RULES):
    symbols = list(tickers) + [rules.benchmark]
    raw = yf.download(symbols, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    op = raw["Open"].dropna(how="all")
    cl = raw["Close"].reindex(op.index)
    vol = raw["Volume"].reindex(op.index)
    return op, cl, vol

def select(cl, vol, i, stocks, rules=RULES):
    """Picks using information available at the close of row i only."""
    mom = cl[stocks].iloc[i - rules.skip] / cl[stocks].iloc[i - rules.lookback] - 1
    w = rules.liquidity_window
    traded = (cl[stocks] * vol[stocks]).iloc[i - w + 1 : i + 1].mean()
    ok = traded >= rules.min_traded_value
    return mom[ok].dropna().sort_values(ascending=False).head(rules.top_n)

def backtest(op, cl, vol, stocks, rules=RULES):
    out, n = [], len(cl.index)
    # signal at close of day i, enter next open, exit open of i+1+rebalance
    for i in range(rules.lookback, n - rules.rebalance - 1, rules.rebalance):
        picks = select(cl, vol, i, stocks, rules)
        if picks.empty:
            continue
        e, x = i + 1, i + 1 + rules.rebalance
        r = (op[picks.index].iloc[x] / op[picks.index].iloc[e] - 1).dropna()
        if r.empty:
            continue
        b = op[rules.benchmark].iloc[x] / op[rules.benchmark].iloc[e] - 1
        out.append({
            "signal_date": cl.index[i].date(),
            "names": len(r),
            "strategy": r.mean() - 2 * rules.cost_per_side,   # buy + sell costs
            "benchmark": b,
            "picks": " ".join(picks.index),
        })
    return pd.DataFrame(out)

def summarize(df, rules=RULES):
    if df.empty:
        return {"periods": 0}
    r, b = df["strategy"], df["benchmark"]
    eq = (1 + r).cumprod()
    years = len(r) * rules.rebalance / 252
    ppy = 252 / rules.rebalance
    ex = r - b
    return {
        "periods": len(r),
        "CAGR": round(eq.iloc[-1] ** (1 / years) - 1, 4),
        "benchmark_CAGR": round((1 + b).prod() ** (1 / years) - 1, 4),
        "max_drawdown": round((eq / eq.cummax() - 1).min(), 4),
        "sharpe_annual": round(r.mean() / r.std() * np.sqrt(ppy), 2) if r.std() > 0 else None,
        "hit_rate_vs_benchmark": round((ex > 0).mean(), 3),
        "avg_excess_per_period": round(ex.mean(), 4),
    }

def live(tickers, rules=RULES, log_path="signals_log.csv"):
    start = (dt.date.today() - dt.timedelta(days=700)).isoformat()
    op, cl, vol = load(tickers, start, rules=rules)
    stocks = [t for t in tickers if t in cl.columns]
    i = len(cl.index) - 1
    signal_date = cl.index[i].date().isoformat()
    picks = select(cl, vol, i, stocks, rules)
    mom = cl[stocks].iloc[i - rules.skip] / cl[stocks].iloc[i - rules.lookback] - 1

    seen = set()
    if os.path.exists(log_path):
        with open(log_path, newline="") as f:
            seen = {(r["signal_date"], r["rule_version"]) for r in csv.DictReader(f)}
    if (signal_date, rules.version) in seen:
        print(f"Already logged for {signal_date} under {rules.version}. Nothing written.")
        return

    new = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["signal_date", "rule_version", "rank", "ticker",
                        "momentum", "logged_at", "status", "planned_entry"])
        for rank, t in enumerate(picks.index, 1):
            w.writerow([signal_date, rules.version, rank, t, round(mom[t], 4),
                        dt.datetime.now().isoformat(timespec="seconds"),
                        "OPEN", "next session open"])
    print(f"Signal date {signal_date} | rule {rules.version} | {len(picks)} picks logged:")
    print(picks.round(4).to_string())

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "backtest"
    tickers = pd.read_csv("universe.csv")["ticker"].tolist()
    if mode == "backtest":
        op, cl, vol = load(tickers, "2015-01-01")
        stocks = [t for t in tickers if t in cl.columns]
        df = backtest(op, cl, vol, stocks)
        df.to_csv("backtest_periods.csv", index=False)
        hold = pd.Timestamp(HOLDOUT_START).date()
        print("DEVELOPMENT:", summarize(df[df.signal_date < hold]))
        print("HOLDOUT:    ", summarize(df[df.signal_date >= hold]))
        print("Full rows saved to backtest_periods.csv")
    elif mode == "live":
        live(tickers)
    else:
        print("Use: backtest | live")
