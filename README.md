# AlphaDecay

**How fast does order-book alpha die?** A short-horizon predictability study built from raw NASDAQ
TotalView-ITCH 5.0 data: 7 trading days, **2.37 billion messages**, 20 stocks. A C++ book builder feeds the
Python research code.

> **Answer (locked test on held-out stocks *and* held-out days):** L1 imbalance and order flow predict 1–30 s
> returns (IC 0.13–0.20 in large-tick stocks, 78% hit rate at 1 s; placebo ≈ 0). Crossing the spread on that
> signal never pays: gross edge covers 15–35% of the cost. The signal's information is **~98% intact at 10 µs but
> only 55–63% at 1 ms** in large-tick names. It is a fast, maker-side signal.

📄 **[Research report](docs/REPORT.md)** · 🔢 [Every number and its source](docs/RESULTS.md) · 📊 [All tables](docs/TABLES.md)

![Latency decay](figures/test_3_latency_decay.png)

## Research questions

1. **Predictability:** do imbalance / order-flow-imbalance (OFI) / trade-flow signals predict 1, 5, 30 s mid returns on unseen stocks and days? Does depth help?
2. **Economics:** after the spread and fees, where does the edge survive?
3. **Timescales:** if you react Δ after the information arrives (0 → 10 s), how fast does the edge decay?

## How it's built

```
ITCH 5.0 .gz ──► parser/itch2events.cpp ──► 44-byte event records (top of book, depth 2-5, signed trades)
  (~6M msg/s incl. gzip,                        │
   0 open orders at every close)                ├─► research/features.py   as-of features + targets (look-ahead tested)
                                                ├─► research/modeling.py   ridge, boosted trees, IC, Newey-West, bootstrap, placebo
                                                ├─► research/backtest.py   event-time taker backtest: delay Δ + fill rule
                                                └─► research/evaluate.py   validation (logged) → locked test (runs once)
```

| Guard against fooling yourself | How |
|---|---|
| Look-ahead | features are as-of; test perturbs all future events and asserts features are unchanged |
| Leakage | placebo: targets shifted ≥10 min, model **retrained**; IC ≈ 0 |
| Overlapping horizons | Newey–West t-stats (naive t-stats were up to 11× too large) |
| Overfitting | universe rule fixed in advance; stocks *and* days held out; one validation run; test script refuses to run twice |
| Optimistic fills | fill only if the touch is still there with ≥ 100 shares when the order arrives; fill rate and miss reasons reported |

## Reproduce

Requires a C++20 compiler with zlib, [uv](https://github.com/astral-sh/uv), ~35 GB of disk.

```bash
make venv build        # Python 3.12 env + parser
make data              # download the 7 public ITCH days from emi.nasdaq.com (~31 GB)
make scan universe     # day-1 activity scan → config/universe.json (already committed)
make events grid       # rebuild books (≈1 min/day), build the 250 ms grid
make validation        # fits on train days, scores the validation day, appends results/trial_log.csv
make test              # LOCKED: held-out stocks × held-out days; refuses to run if results/test.json exists
make figures && .venv/bin/python -m research.tables
make check             # 12 tests
```

## Layout

```
parser/       C++ ITCH 5.0 parser + full-depth book builder
research/     config, io, universe, features, dataset, modeling, backtest, evaluate, figures, tables
tests/        parser (hand-built ITCH), OFI, look-ahead, fill rule, half-life
config/       universe.json, symbols.txt (fixed before modelling)
results/      validation.json, test.json, trial_log.csv, chosen.json
figures/      validation_* and test_* figures
docs/         REPORT.md, RESULTS.md, TABLES.md
logs/         parser output per day (message counts, open orders at close)
```

## Limitations

NASDAQ's own book only, not the consolidated NBBO. Seven days from 2019–2020. The fill rule ignores queue position
and hidden liquidity. Latency is measured on matching-engine timestamps. See [REPORT §8](docs/REPORT.md#8-limitations).

Data: NASDAQ TotalView-ITCH 5.0 public sample files. Raw data is not redistributed here; `make data` downloads it.
