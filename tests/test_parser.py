"""End-to-end test of the C++ ITCH parser on a hand-built message sequence."""
import subprocess
from pathlib import Path

import numpy as np
import pytest

from research.io import EVENT_DTYPE
from tests import itch_synth as I

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "itch2events"


@pytest.fixture(scope="module")
def parsed(tmp_path_factory):
    if not BIN.exists():
        pytest.skip("build/itch2events not built (run make build)")
    d = tmp_path_factory.mktemp("itch")
    msgs = [
        I.R(1, 1, "AAA"),
        I.R(2, 2, "BBB"),
        I.A(1, 10, 100, b"B", 300, "AAA", 100_000),   # bid 10.00 x 300
        I.A(1, 11, 101, b"S", 200, "AAA", 100_100),   # ask 10.01 x 200
        I.A(2, 12, 200, b"B", 999, "BBB", 500_000),   # other stock, not tracked
        I.A(1, 13, 102, b"B", 50, "AAA", 99_900),     # bid level 2
        I.E(1, 14, 101, 80),                          # buyer lifts 80 of the ask
        I.X(1, 15, 100, 100),                         # bid 300 -> 200
        I.U(1, 16, 101, 103, 500, 100_200),           # ask moves 10.01x120 -> 10.02x500
        I.C(1, 17, 100, 200, 100_000),                # seller hits remaining bid fully
        I.D(1, 18, 102),                              # bid side empty
        I.P(1, 19, 1000, "AAA", 100_150),             # hidden execution: no record
        I.H(1, 20, "AAA", b"H"),                      # halt
    ]
    raw = d / "t.gz"
    I.write(raw, msgs)
    (d / "syms.txt").write_text("AAA\n")
    subprocess.run([str(BIN), "--events", str(raw), str(d / "syms.txt"), str(d)], check=True,
                   capture_output=True)
    scan = d / "scan.csv"
    subprocess.run([str(BIN), "--scan", str(raw), str(scan)], check=True, capture_output=True)
    return np.fromfile(d / "AAA.bin", dtype=EVENT_DTYPE), scan.read_text(), d


def test_untracked_stock_not_written(parsed):
    _, _, d = parsed
    assert not (d / "BBB.bin").exists()


def test_book_sequence(parsed):
    ev, _, _ = parsed
    rows = [tuple(int(x) for x in r) for r in ev]
    # ts, bid_px, bid_sz, ask_px, ask_sz, bid_d25, ask_d25, trade_sz, trade_px, state
    assert rows == [
        (10, 100_000, 300, 0, 0, 0, 0, 0, 0, 1),
        (11, 100_000, 300, 100_100, 200, 0, 0, 0, 0, 1),
        (13, 100_000, 300, 100_100, 200, 50, 0, 0, 0, 1),
        (14, 100_000, 300, 100_100, 120, 50, 0, 80, 100_100, 1),      # buyer-initiated +80
        (15, 100_000, 200, 100_100, 120, 50, 0, 0, 0, 1),
        (16, 100_000, 200, 100_200, 500, 50, 0, 0, 0, 1),
        (17, 99_900, 50, 100_200, 500, 0, 0, -200, 100_000, 1),       # seller-initiated -200
        (18, 0, 0, 100_200, 500, 0, 0, 0, 0, 1),
        (20, 0, 0, 100_200, 500, 0, 0, 0, 0, 0),                      # halted
    ]


def test_scan_counts_hidden_volume_and_metadata(parsed):
    _, scan, _ = parsed
    line = [l for l in scan.splitlines() if l.startswith("AAA,")][0]
    sym, market, issue, etp, shares, vwap, adds = line.split(",")
    assert (market, issue, etp) == ("Q", "C", "N")
    assert int(shares) == 80 + 200 + 1000
    assert float(vwap) == pytest.approx((80 * 10.01 + 200 * 10.00 + 1000 * 10.015) / 1280, abs=1e-4)
