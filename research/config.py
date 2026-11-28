"""Fixed choices of the study. Everything here was decided before looking at results."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EVENTS = ROOT / "data" / "events"
SCAN = ROOT / "data" / "scan"
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
UNIVERSE_FILE = ROOT / "config" / "universe.json"

# ITCH sample days, chronological. Split is chronological: 4 train / 1 validation / 2 locked test.
DAYS = ["2019-01-30", "2019-03-27", "2019-07-30", "2019-08-30", "2019-10-30", "2019-12-30", "2020-01-30"]
TRAIN_DAYS = DAYS[:4]
VAL_DAYS = DAYS[4:5]
TEST_DAYS = DAYS[5:]
SELECTION_DAY = DAYS[0]


def raw_file(day: str) -> Path:
    y, m, d = day.split("-")
    return RAW / f"{m}{d}{y}.NASDAQ_ITCH50.gz"


# Session filter: drop the first and last 10 minutes (auction effects).
SESSION_START_NS = (9 * 3600 + 40 * 60) * 10**9
SESSION_END_NS = (15 * 3600 + 50 * 60) * 10**9

TICK = 100  # $0.01 in ITCH price units (price * 10000)

# Features
GRID_NS = 250_000_000  # 250 ms statistics grid
FLOW_WINDOWS_S = [1, 10]
DEPTH_NORM_WINDOW_S = 300
HORIZONS_S = [1, 5, 30]
CORE_FEATURES = ["imb", "ofi_1s", "ofi_10s", "tf_1s", "tf_10s", "spread"]
DEPTH_FEATURE = "dimb"

# Economics
ORDER_SIZE = 100            # shares
TAKER_FEE_CENTS = 0.30      # $0.0030 per share per side
LATENCIES_NS = [0, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000, 10_000_000_000]

# Hotpath measured latencies (from the Hotpath repo's RESULTS), for marking on the decay plot.
HOTPATH_PACKET_TO_ORDER_NS = 375
HOTPATH_TO_WIRE_NS = 3_300
