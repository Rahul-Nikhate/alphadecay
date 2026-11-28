# RESULTS: every claimed number and where it comes from

Rule: a number goes on the resume or in an interview only if it is in this file. Full tables:
[`docs/TABLES.md`](TABLES.md) (generated from `results/validation.json` and `results/test.json`).

Machine: Apple M1 Pro (10 cores, 16 GB), macOS, Apple clang 17 `-O2`, Python 3.12.
Locked test produced once at `2026-11-29T04:49:39` (`results/test.json`); one validation run (`results/trial_log.csv`).

## Data and pipeline

| Claim | Value | Source |
|---|---|---|
| Trading days | 7: 2019-01-30, 03-27, 07-30, 08-30, 10-30, 12-30, 2020-01-30 | `research/config.py` |
| Raw ITCH messages parsed | **2,369,197,548** (368.4M, 422.3M, 282.2M, 310.3M, 294.0M, 268.7M, 423.3M) | `logs/events_*.log`, `messages:` line |
| Parser speed | 368.4M messages in 56.4 s (scan, **6.5M msg/s**) and 62.5 s (book rebuild for 20 stocks, **5.9M msg/s**), single thread, *including* gzip decompression | `time ./build/itch2events ...` on 2019-01-30 |
| Book correctness | **0 open orders** left at the end of every one of the 7 days (every add matched by executions/cancels/deletes/replaces); gzip stream verified to clean EOF + CRC | `live orders at end: 0` in each log |
| Universe | 20 NASDAQ Global Select common stocks: 10 large-tick ($5–40), 10 small-tick ($150–1500), top by dollar volume on day 1; 6 held out | `config/universe.json` |
| Event records | 49,809,802 (top-of-book + depth 2–5 + signed trades, one per change) | `data/events/*/*.bin` / 44 bytes |
| Statistics grid | 12,432,000 rows (250 ms, 09:40–15:50, 140 stock-days) | `data/features/grid` |
| Tests | 12 (parser on hand-built ITCH, OFI by hand, look-ahead perturbation, fill rule, half-life) | `make check` |

## RQ1: predictability (locked test = held-out stocks × held-out days, T1)

| Claim | Value | Source |
|---|---|---|
| IC, large-tick, 1 / 5 / 30 s | **0.128 / 0.187 / 0.204**, CIs [0.082, 0.180] / [0.147, 0.226] / [0.156, 0.255] | T1 |
| IC, small-tick, 1 / 5 / 30 s | **0.090 / 0.101 / 0.042** | T1 |
| Hit rate on non-zero moves, large-tick | **78.2%** (1 s), 74.1% (5 s), 66.0% (30 s) | T1 |
| Positive IC on every held-out stock-day | 6/6 in all cells except small-tick 30 s (5/6) | T1 |
| Placebo IC (targets shifted ≥10 min, model retrained) | −0.004 to +0.005 on the locked test; up to −0.014 on validation (small-tick 30 s) | T1, T4 |
| Depth (levels 2–5) adds | at most +0.004 IC (small-tick 30 s); otherwise ±0.003 | T1 |
| Gradient-boosted trees vs ridge | at most +0.003 better; 0.024 *worse* at large-tick 30 s | T1 |
| Flow features matter only in small-tick | small-tick L1-only 0.058 → core 0.090 (1 s), 0.066 → 0.101 (5 s); large-tick L1-only = core | T1 |
| Newey–West vs naive OLS t | large-tick imbalance 30 s: 30.0 vs 167.5 (5.6×); `tf_10s` 30 s: **0.9 vs 9.2** (significant only under the wrong test) | T5 |
| Generalisation decomposition, large-tick 1 s | train stocks × new days 0.179; new stocks × train days 0.129; new × new 0.128 (the drop comes from new *stocks*, not new days) | T1–T3 |
| R² caveat | large-tick 1 s R² = −0.030 on held-out stocks despite IC 0.128: the ranking transfers, the bps scale does not (1 tick is 2.5–17 bps across $5–40 prices) | T1 |

## RQ2: economics

| Claim | Value | Source |
|---|---|---|
| Strict rule (predicted move ≥ spread + 2 × $0.003 fee) | **0 trades** in large-tick stocks at any horizon; small-tick: 7–213 fills, net −24 to −27 ¢/share | T10 |
| Top-1% rule, large-tick, Δ = 0 | gross 0.42 / 0.54 / 0.56 ¢ vs cost 1.61 ¢ → net −1.19 / −1.07 / −1.06 ¢ (1 / 5 / 30 s) | T9 |
| Top-1% rule, small-tick, Δ = 0 | gross 5.8 / 9.0 / 8.3 ¢ vs cost 39–41 ¢ | T9 |
| Gross edge as share of cost | **15–35%** | T9 |
| Top decile's 5 s move, large-tick | 0.15 ¢ vs mean half-spread 0.60 ¢ | T8 |
| Why fills fail at Δ = 0 | 73–84% of large-tick attempts: < 100 shares displayed on the side we need (the signal fires when that queue is nearly gone) | T9 |

## RQ3: latency

| Claim | Value | Source |
|---|---|---|
| IC kept at Δ = 10 µs | 0.97–0.99 in every group/horizon, both validation and test | T6, T7 |
| IC kept at Δ = 1 ms, large-tick 1 s | **0.63** (test), 0.55 (validation) | T6, T7 |
| IC kept at Δ = 1 ms, small-tick 1 s | 0.76 (test), 0.73 (validation) | T6, T7 |
| IC half-life, large-tick 1 s | 14.5 ms (test), 2.7 ms (validation): unstable because the curve is flat from 10 ms to 1 s; quote the 1 ms ratio instead | T6, T7 |
| Gross edge per filled trade vs delay, large-tick 1 s (top-1%) | 0.42 ¢ (0) → 0.25 ¢ (1 ms) → 0.08 ¢ (1 s) | T9 |
| Misses due to price moving at Δ = 1 ms, large-tick | 64–73% of attempts (vs 0% at Δ = 0) | T9 |
| Small-tick IC rises again at Δ = 100 ms | observed in both sets; "flickering quote" explanation tested on training data and **rejected** (< 2% of mids move and revert within 100 ms) | T6, T7, `docs/REPORT.md` §7 |
