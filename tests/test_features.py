import numpy as np
import pytest

from research import config
from research.features import StockDay, ofi_increments
from research.io import EVENT_DTYPE


def make_events(n=5000, seed=0, t0=None):
    rng = np.random.default_rng(seed)
    t0 = config.SESSION_START_NS - 600 * 10**9 if t0 is None else t0
    ev = np.zeros(n, dtype=EVENT_DTYPE)
    ev["ts"] = t0 + np.cumsum(rng.integers(1_000_000, 2_000_000_000, n))
    bid = 100_000 + 100 * np.cumsum(rng.choice([-1, 0, 0, 0, 1], n))
    spread = 100 * rng.choice([1, 1, 1, 2], n)
    ev["bid_px"], ev["ask_px"] = bid, bid + spread
    ev["bid_sz"] = rng.integers(100, 2000, n)
    ev["ask_sz"] = rng.integers(100, 2000, n)
    ev["bid_d25"] = rng.integers(0, 5000, n)
    ev["ask_d25"] = rng.integers(0, 5000, n)
    ev["trade_sz"] = rng.choice([0, 0, 0, 100, -100], n)
    ev["state"] = 1
    return ev


def test_ofi_hand_example():
    # (bid px, bid sz, ask px, ask sz)
    bp = np.array([100, 100, 101, 101, 100])
    bs = np.array([10, 15, 5, 5, 20])
    ap = np.array([102, 102, 102, 101, 101])
    as_ = np.array([8, 8, 6, 9, 4])
    e = ofi_increments(bp, bs, ap, as_)
    # n=1: bid same (15-10=+5), ask same (-(8-8)=0) -> 5
    # n=2: bid up -> +5 ; ask same: -6 + 8 = +2 -> 7
    # n=3: bid same: 5-5=0 ; ask down -> -9 -> -9
    # n=4: bid down -> -5 ; ask same: -4 + 9 = 5 -> 0
    assert e.tolist() == [0, 5, 7, -9, 0]


def test_no_lookahead():
    ev = make_events()
    sd = StockDay(ev)
    t = np.array([config.SESSION_START_NS + 60 * 10**9, int(ev["ts"][3000])])
    f0 = sd.features(t)
    for cut_t in t:
        ev2 = ev.copy()
        fut = ev2["ts"] > cut_t
        rng = np.random.default_rng(1)
        ev2["bid_sz"][fut] = rng.integers(1, 10**6, fut.sum())
        ev2["ask_sz"][fut] = rng.integers(1, 10**6, fut.sum())
        ev2["bid_px"][fut] += 500
        ev2["ask_px"][fut] += 700
        ev2["trade_sz"][fut] = 10**5
        f1 = StockDay(ev2).features(t)
        row = int(np.where(t == cut_t)[0][0])
        np.testing.assert_allclose(f0.iloc[row].values, f1.iloc[row].values)


def test_target_uses_future_only():
    ev = make_events()
    sd = StockDay(ev)
    t = int(ev["ts"][2000])
    k = sd.k(t)
    j = sd.k(t + 5 * 10**9) - 1
    expected = 1e4 * (sd.mid[j] - sd.mid[k - 1]) / sd.mid[k - 1]
    assert sd.fwd_return_bps(np.array([t]), 5 * 10**9)[0] == pytest.approx(expected)


def test_window_flow_matches_bruteforce():
    ev = make_events()
    sd = StockDay(ev)
    t = int(ev["ts"][2500]) + 7
    m = (ev["ts"] > t - 10 * 10**9) & (ev["ts"] <= t)
    mn = (ev["ts"] > t - 300 * 10**9) & (ev["ts"] <= t)
    depth = ((ev["bid_sz"][mn] + ev["ask_sz"][mn]) / 2).mean()
    f = sd.features(np.array([t]))
    assert f["tf_10s"][0] == pytest.approx(ev["trade_sz"][m].sum() / depth)
