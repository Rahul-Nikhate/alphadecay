"""Event-time taker backtest with reaction delay and a fill rule (RQ2, RQ3).

At every book event (decision time t) the model predicts the h-second return. Two pre-declared entry rules:
  * "cost":  predicted move in cents >= round-trip cost (spread + 2 x taker fee)  -- the strict economic test
  * "top1":  |prediction| >= the 99th percentile of |prediction| on the training grid -- always trades, so
             gross/net/fill can be traced across every delay
We then try to take liquidity for ORDER_SIZE shares, arriving at t + delta.

Fill rule (competition proxy): at t + delta the touch on our side must be at the same or a better price
than at t and show at least ORDER_SIZE shares; otherwise the trade is missed (someone faster took it).
Exit: take liquidity at t + delta + h. One open position per stock at a time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config
from .features import StockDay


def predict_at_events(sd: StockDay, model, horizon_s: int, max_t=None):
    t = sd.decision_times()
    t = t[t + horizon_s * 10**9 + max(config.LATENCIES_NS) <= sd.ts[-1]] if max_t is None else t
    X = sd.features(t)
    return t, model.predict(X)


def run_backtest(sd: StockDay, t: np.ndarray, pred_bps: np.ndarray, horizon_s: int, delta_ns: int,
                 rule: str = "cost", top_threshold_bps: float = np.inf) -> dict:
    h = horizon_s * 10**9
    i = sd.k(t) - 1
    mid_cents = sd.mid[i] / 100.0
    pred_cents = pred_bps / 1e4 * mid_cents
    spread_cents = (sd.ap[i] - sd.bp[i]) / 100.0
    cost_rt = spread_cents + 2 * config.TAKER_FEE_CENTS
    if rule == "cost":
        cand = np.nonzero(np.abs(pred_cents) >= cost_rt)[0]
    elif rule == "top1":
        cand = np.nonzero(np.abs(pred_bps) >= top_threshold_bps)[0]
    else:
        raise ValueError(rule)
    n_signals_raw = len(cand)
    if len(cand) == 0:
        return _empty(n_signals_raw)
    tc = t[cand]
    ic_ = i[cand]
    dirn = np.sign(pred_cents[cand]).astype(np.int64)
    j = sd.k(tc + delta_ns) - 1          # book state when our order arrives
    x = sd.k(tc + delta_ns + h) - 1      # book state at exit
    buy = dirn > 0
    price_ok = np.where(buy, sd.ap[j] <= sd.ap[ic_], sd.bp[j] >= sd.bp[ic_])
    size_ok = np.where(buy, sd.as_[j], sd.bs[j]) >= config.ORDER_SIZE
    fillable = price_ok & size_ok
    entry = np.where(buy, sd.ap[j], sd.bp[j]) / 100.0
    exit_ = np.where(buy, sd.bp[x], sd.ap[x]) / 100.0
    pnl = dirn * (exit_ - entry) - 2 * config.TAKER_FEE_CENTS
    gross_mid = dirn * (sd.mid[x] - sd.mid[j]) / 100.0
    half_spreads = (sd.ap[j] - sd.bp[j] + sd.ap[x] - sd.bp[x]) / 200.0

    # sequential pass: one position at a time; a missed trade does not block the next signal
    busy_until = -1
    attempts = fills = miss_price = miss_size = 0
    took = []
    for n in range(len(tc)):
        if tc[n] < busy_until:
            continue
        attempts += 1
        if not fillable[n]:
            if not price_ok[n]:
                miss_price += 1
            else:
                miss_size += 1
            continue
        fills += 1
        took.append(n)
        busy_until = tc[n] + delta_ns + h
    took = np.array(took, dtype=np.int64)
    if fills == 0:
        r = _empty(n_signals_raw)
        r.update(attempts=attempts, miss_price=miss_price, miss_size=miss_size)
        return r
    return {
        "signals": n_signals_raw,
        "attempts": attempts,
        "miss_price": miss_price,
        "miss_size": miss_size,
        "fills": fills,
        "fill_rate": fills / attempts,
        "gross_mid_cents": float(gross_mid[took].mean()),
        "cost_cents": float(half_spreads[took].mean() + 2 * config.TAKER_FEE_CENTS),
        "net_cents": float(pnl[took].mean()),
        "net_total_usd": float(pnl[took].sum() * config.ORDER_SIZE / 100.0),
        "net_sum_cents": float(pnl[took].sum()),
        "gross_sum_cents": float(gross_mid[took].sum()),
        "cost_sum_cents": float((half_spreads[took] + 2 * config.TAKER_FEE_CENTS).sum()),
    }


def _empty(n_signals):
    return {"signals": n_signals, "attempts": 0, "miss_price": 0, "miss_size": 0, "fills": 0, "fill_rate": np.nan, "gross_mid_cents": np.nan,
            "cost_cents": np.nan, "net_cents": np.nan, "net_total_usd": 0.0, "net_sum_cents": 0.0,
            "gross_sum_cents": 0.0, "cost_sum_cents": 0.0}


def ic_decay(sd: StockDay, t: np.ndarray, pred_bps: np.ndarray, horizon_s: int, max_n=200_000, seed=0) -> dict:
    """Spearman IC between the prediction made at t and the return from t+delta to t+delta+h."""
    if len(t) > max_n:
        idx = np.sort(np.random.default_rng(seed).choice(len(t), max_n, replace=False))
        t, pred_bps = t[idx], pred_bps[idx]
    out = {}
    for d in config.LATENCIES_NS:
        y = sd.fwd_return_bps(t, horizon_s * 10**9, delay_ns=d)
        out[d] = float(spearmanr(pred_bps, y).statistic)
    return out


def half_life(deltas_ns, values) -> float:
    """Delay (ns) at which values fall to half of values[0], log-linear interpolation; nan if never."""
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(v[0]) or v[0] <= 0:
        return float("nan")
    target = v[0] / 2
    d = np.asarray(deltas_ns, dtype=np.float64)
    for n in range(1, len(v)):
        if v[n] <= target:
            x0 = np.log10(max(d[n - 1], 1.0))
            x1 = np.log10(d[n])
            f = (v[n - 1] - target) / (v[n - 1] - v[n])
            return float(10 ** (x0 + f * (x1 - x0)))
    return float("nan")


def aggregate(rows: list[dict]) -> dict:
    """Combine per-stock-day backtest results (trade-weighted)."""
    df = pd.DataFrame(rows)
    fills = df.fills.sum()
    att = df.attempts.sum()
    base = {"stock_days": int(len(df)), "signals": int(df.signals.sum()), "attempts": int(att),
            "miss_price_frac": round(float(df.miss_price.sum() / att), 4) if att else None,
            "miss_size_frac": round(float(df.miss_size.sum() / att), 4) if att else None}
    if fills == 0:
        return {**base, "fills": 0}
    return {
        **base,
        "fills": int(fills),
        "fill_rate": round(float(fills / att), 4),
        "trades_per_stock_day": round(float(fills / len(df)), 1),
        "gross_mid_cents": round(float(df.gross_sum_cents.sum() / fills), 4),
        "cost_cents": round(float(df.cost_sum_cents.sum() / fills), 4),
        "net_cents": round(float(df.net_sum_cents.sum() / fills), 4),
        "net_total_usd": round(float(df.net_total_usd.sum()), 2),
    }
