"""Build the 250 ms statistics grid (features + targets) for every stock-day."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from . import config, universe
from .features import StockDay, grid_frame
from .io import event_path, load


def grid_path(day, sym):
    return config.FEATURES / "grid" / day / f"{sym}.parquet"


def build_one(args):
    day, sym = args
    out = grid_path(day, sym)
    if out.exists():
        return day, sym, "cached"
    if not event_path(day, sym).exists():
        return day, sym, "missing"
    ev = load(day, sym)
    if len(ev) < 1000:
        return day, sym, f"too few events ({len(ev)})"
    df = grid_frame(StockDay(ev))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.astype({c: "float32" for c in df.columns if c != "t"}).to_parquet(out, index=False)
    return day, sym, f"{len(ev)} events -> {len(df)} rows"


def load_grid(days, syms, columns=None) -> pd.DataFrame:
    parts = []
    for day in days:
        for sym in syms:
            p = grid_path(day, sym)
            if not p.exists():
                continue
            df = pd.read_parquet(p, columns=columns)
            df["day"] = day
            df["sym"] = sym
            df["group"] = universe.group_of(sym)
            parts.append(df)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    days = sys.argv[1:] or config.DAYS
    jobs = [(d, s) for d in days for s in universe.symbols()]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for day, sym, msg in ex.map(build_one, jobs):
            print(day, sym, msg, flush=True)
