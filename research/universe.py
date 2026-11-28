"""Universe selection from the selection-day scan. Run once; the result is committed to config/universe.json.

Rule (fixed in advance, see docs/REPORT.md): NASDAQ Global Select common stocks, not ETPs, ranked by
executed dollar volume. Top 10 with VWAP in [$5, $40] are large-tick; top 10 with VWAP in [$150, $1500]
are small-tick. In each group, liquidity ranks 3, 6, 9 (1-based) are held-out test stocks.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config

LARGE_TICK_RANGE = (5.0, 40.0)
SMALL_TICK_RANGE = (150.0, 1500.0)
N_PER_GROUP = 10
TEST_RANKS = {3, 6, 9}


def select(scan: pd.DataFrame) -> dict:
    s = scan[(scan.market == "Q") & (scan.issue == "C") & (scan.etp != "Y")].copy()
    s["dollar_volume"] = s.exec_shares * s.vwap
    out = {"rule": __doc__.strip(), "selection_day": config.SELECTION_DAY, "groups": {}}
    for name, (lo, hi) in [("large_tick", LARGE_TICK_RANGE), ("small_tick", SMALL_TICK_RANGE)]:
        g = s[(s.vwap >= lo) & (s.vwap <= hi)].nlargest(N_PER_GROUP, "dollar_volume")
        rows = []
        for rank, r in enumerate(g.itertuples(), start=1):
            rows.append(
                {
                    "symbol": r.symbol,
                    "rank": rank,
                    "vwap": round(r.vwap, 2),
                    "dollar_volume_musd": round(r.dollar_volume / 1e6, 1),
                    "split": "test" if rank in TEST_RANKS else "train",
                }
            )
        out["groups"][name] = rows
    return out


def load_universe() -> dict:
    return json.loads(config.UNIVERSE_FILE.read_text())


def symbols(split: str | None = None, group: str | None = None) -> list[str]:
    u = load_universe()
    res = []
    for gname, rows in u["groups"].items():
        if group and gname != group:
            continue
        res += [r["symbol"] for r in rows if split is None or r["split"] == split]
    return res


def group_of(sym: str) -> str:
    for gname, rows in load_universe()["groups"].items():
        if any(r["symbol"] == sym for r in rows):
            return gname
    raise KeyError(sym)


if __name__ == "__main__":
    scan = pd.read_csv(config.SCAN / f"{config.SELECTION_DAY}.csv", keep_default_na=False)
    u = select(scan)
    config.UNIVERSE_FILE.write_text(json.dumps(u, indent=2) + "\n")
    for g, rows in u["groups"].items():
        print(g, [(r["symbol"], r["vwap"], r["split"]) for r in rows])
    all_syms = [r["symbol"] for rows in u["groups"].values() for r in rows]
    (config.ROOT / "config" / "symbols.txt").write_text("\n".join(all_syms) + "\n")
