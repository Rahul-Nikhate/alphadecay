"""Loading the C++ parser's event records."""
from __future__ import annotations

import numpy as np

from . import config

EVENT_DTYPE = np.dtype(
    [
        ("ts", "<i8"),
        ("bid_px", "<i4"),
        ("bid_sz", "<i4"),
        ("ask_px", "<i4"),
        ("ask_sz", "<i4"),
        ("bid_d25", "<i4"),
        ("ask_d25", "<i4"),
        ("trade_sz", "<i4"),
        ("trade_px", "<i4"),
        ("state", "<i4"),
    ]
)
assert EVENT_DTYPE.itemsize == 44


def event_path(day: str, sym: str):
    return config.EVENTS / day / f"{sym}.bin"


def load_raw(day: str, sym: str) -> np.ndarray:
    return np.fromfile(event_path(day, sym), dtype=EVENT_DTYPE)


# Book state is kept from the open (09:30) to the close (16:00) so that trailing windows at 09:40 have
# history and 30 s targets at 15:50 exist; decisions and samples are restricted to 09:40-15:50 later.
STATE_START_NS = (9 * 3600 + 30 * 60) * 10**9
STATE_END_NS = 16 * 3600 * 10**9


def clean(ev: np.ndarray) -> np.ndarray:
    """Keep events between open and close, while trading, with a valid uncrossed two-sided book."""
    ok = (
        (ev["ts"] >= STATE_START_NS)
        & (ev["ts"] <= STATE_END_NS)
        & (ev["state"] == 1)
        & (ev["bid_px"] > 0)
        & (ev["ask_px"] > ev["bid_px"])
        & (ev["bid_sz"] > 0)
        & (ev["ask_sz"] > 0)
    )
    return ev[ok]


def load(day: str, sym: str) -> np.ndarray:
    return clean(load_raw(day, sym))
