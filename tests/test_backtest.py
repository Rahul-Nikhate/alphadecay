import numpy as np
import pytest

from research import config
from research.backtest import half_life, run_backtest
from research.features import StockDay
from research.io import EVENT_DTYPE

S = 10**9
T0 = config.SESSION_START_NS


def book(rows):
    """rows: (t_offset_ns, bid_px, bid_sz, ask_px, ask_sz)"""
    ev = np.zeros(len(rows), dtype=EVENT_DTYPE)
    for n, (dt, bp, bs, ap, as_) in enumerate(rows):
        ev[n] = (T0 + dt, bp, bs, ap, as_, 0, 0, 0, 0, 1)
    return StockDay(ev)


def test_fill_then_exit_pnl():
    # decision at 0; ask 10.01 x 500; after 5 s bid is 10.03
    sd = book([(0, 100_000, 500, 100_100, 500), (5 * S, 100_300, 500, 100_400, 500)])
    r = run_backtest(sd, np.array([T0]), np.array([100.0]), horizon_s=5, delta_ns=0, rule="cost")
    assert r["fills"] == 1
    # buy at 10.01, sell at 10.03 -> +2c - 2 x 0.30c fees
    assert r["net_cents"] == pytest.approx(2.0 - 2 * config.TAKER_FEE_CENTS)
    # gross (mid to mid): 10.005 -> 10.035 = 3c
    assert r["gross_mid_cents"] == pytest.approx(3.0)


def test_missed_when_price_moves_before_arrival():
    # ask lifted to 10.02 at +5 us; we arrive at +10 us -> miss (price)
    sd = book([(0, 100_000, 500, 100_100, 500), (5_000, 100_100, 300, 100_200, 500),
               (10 * S, 100_300, 500, 100_400, 500)])
    r = run_backtest(sd, np.array([T0]), np.array([100.0]), horizon_s=5, delta_ns=10_000, rule="cost")
    assert r["fills"] == 0 and r["miss_price"] == 1


def test_missed_when_size_too_small():
    sd = book([(0, 100_000, 500, 100_100, 40), (10 * S, 100_300, 500, 100_400, 500)])
    r = run_backtest(sd, np.array([T0]), np.array([100.0]), horizon_s=5, delta_ns=0, rule="cost")
    assert r["fills"] == 0 and r["miss_size"] == 1


def test_one_position_at_a_time():
    sd = book([(0, 100_000, 500, 100_100, 500), (20 * S, 100_000, 500, 100_100, 500)])
    t = T0 + np.array([0, 1 * S, 2 * S, 6 * S])
    r = run_backtest(sd, t, np.full(4, 100.0), horizon_s=5, delta_ns=0, rule="cost")
    assert r["attempts"] == 2 and r["fills"] == 2  # t=1s and 2s are skipped while the first trade is open


def test_half_life():
    d = [0, 10, 100, 1000]
    assert half_life(d, [1.0, 0.9, 0.5, 0.1]) == pytest.approx(100)
    assert half_life(d, [1.0, 0.9, 0.8, 0.7]) != half_life(d, [1.0, 0.9, 0.8, 0.7])  # nan when never halves
