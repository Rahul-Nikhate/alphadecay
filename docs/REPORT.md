# AlphaDecay: how fast does order-book alpha die?

*A short-horizon predictability study on raw NASDAQ TotalView-ITCH 5.0 data (7 days, 2.37 billion messages, 20 stocks).*

Every number below is in [`RESULTS.md`](RESULTS.md) with its source; full tables in [`TABLES.md`](TABLES.md).

---

## 1. Questions and answers

| | Question | Answer (locked test: held-out stocks on held-out days) |
|---|---|---|
| **RQ1** | Do L1 imbalance, order-flow imbalance (OFI) and trade flow predict 1–30 s mid-price returns out of sample? Does depth help? | **Yes.** IC 0.13–0.20 in large-tick stocks (78% hit rate at 1 s) and 0.04–0.10 in small-tick stocks; placebo IC ≈ 0. Depth (levels 2–5) and gradient-boosted trees add ≤ 0.004 IC. |
| **RQ2** | After the spread and fees, where does a taker strategy make money? | **Nowhere.** A strict "move > cost" rule never triggers in large-tick stocks; the strongest 1% of signals earn 15–35% of their cost. |
| **RQ3** | How fast does the signal lose value if you act Δ after the information arrives? | **Very fast in large-tick names:** ~2% of the information is lost by 10 µs, ~12% by 100 µs, and 37–45% by 1 ms (1 s horizon). Small-tick signals keep 73–76% at 1 ms. |

**One-sentence conclusion:** order-book imbalance is a strong, robust, *fast-decaying* signal whose value is in
deciding *when to quote or cancel*, not in crossing the spread. Large-tick names reward microsecond reaction;
small-tick names reward slower order-flow features.

## 2. Data

- **Source:** NASDAQ TotalView-ITCH 5.0 public sample files (emi.nasdaq.com), full days. Market-by-order: every
  add, execute, cancel, delete and replace, with nanosecond matching-engine timestamps.
- **Days:** 2019-01-30, 2019-03-27, 2019-07-30, 2019-08-30 (train), 2019-10-30 (validation), 2019-12-30 and 2020-01-30 (locked test).
- **Universe rule, fixed before modelling** (`research/universe.py`): on day 1, NASDAQ Global Select common stocks,
  no ETPs, ranked by executed dollar volume. Top 10 priced $5–40 = *large-tick* (on day 1 the spread was one tick 88–100% of
  the time), top 10 priced $150–1500 = *small-tick*. In each group, liquidity ranks 3, 6, 9 are held out.

| Group | Training stocks | Held-out stocks |
|---|---|---|
| Large-tick | AMD, MU, EBAY, AMAT, AAL, SIRI, FITB | CMCSA, CZR, FHB |
| Small-tick | AAPL, FB, NFLX, GOOGL, AMGN, AVGO, LRCX | TSLA, GOOG, ALGN |

- **Pipeline:** a C++ parser (`parser/itch2events.cpp`) streams each gzip file (~6M msg/s single-threaded including
  decompression), rebuilds the full-depth book for the 20 stocks, and writes one 44-byte record each time the
  top-of-book, the depth on levels 2–5, or a trade changes. **Correctness check:** at the end of every day the
  parser holds zero open orders. Every add was matched by executions, cancels, deletes or replaces across 2.37B messages.
- **Cleaning:** 09:40–15:50 only; halted periods removed; crossed/locked books removed.

## 3. Features and targets

All features at time *t* use only events with timestamp ≤ *t*; a unit test perturbs every later event and checks
the features do not change.

| Feature | Definition |
|---|---|
| `imb` | (bid size − ask size) / (bid size + ask size) at the best prices |
| `ofi_1s`, `ofi_10s` | Cont–Kukanov–Stoikov order-flow imbalance summed over the window, divided by the trailing 5-min average L1 depth |
| `tf_1s`, `tf_10s` | signed executed shares (+ if a resting sell was hit) over the window, same normalisation. Hidden executions are excluded because ITCH cannot sign them |
| `spread` | ask − bid in ticks |
| `dimb` | imbalance of levels 2–5 (ablation only) |

**Targets:** mid-price return in basis points over h ∈ {1, 5, 30} s. **Samples:** a 250 ms grid for the statistics
(regular spacing for Newey–West), and *every book event* for the latency study (§6).

## 4. Method and validation protocol

- **Models:** univariate OLS per feature; **ridge** on the six core features (the production candidate: six
  multiply-adds); ridge + depth; ridge on L1 only; **gradient-boosted trees** (scikit-learn HistGradientBoosting) as
  the nonlinearity check. One model per tick group and horizon, fitted on training stocks × training days.
- **Ridge alpha:** chosen on the validation day from {0, 1e2, 1e4, 1e6}.
- **Metrics:** information coefficient (IC: Spearman correlation of prediction and outcome, averaged over
  stock-days), out-of-sample R² against a zero forecast, hit rate on non-zero moves.
- **Inference:** Newey–West (HAC) t-statistics with lags equal to the horizon's overlap (4 to 120 grid steps);
  95% confidence intervals by bootstrapping stock-days.
- **Placebo:** each stock-day's target is circularly shifted by ≥ 10 minutes, the model is **retrained** on the
  shifted targets and scored on shifted targets. Any IC here would mean leakage.
- **Locked test:** `research/evaluate.py --stage test` refuses to run if `results/test.json` exists. It was run once.
  It reports three cells: held-out stocks × held-out days (the headline), training stocks × held-out days, and
  held-out stocks × training days.
- **Trial count:** 1 validation run (`results/trial_log.csv`). Before validation, the backtest was smoke-tested
  in-sample on day 1. That test led to two changes: adding the "top-1%" entry rule and logging why fills fail
  (§5). No change was made after seeing validation or test results.

## 5. Results

### RQ1: predictability

![IC by horizon](../figures/test_1_ic_by_horizon.png)

| Locked test | 1 s | 5 s | 30 s |
|---|---|---|---|
| Large-tick IC [95% CI] | 0.128 [0.082, 0.180] | 0.187 [0.147, 0.226] | 0.204 [0.156, 0.255] |
| Small-tick IC [95% CI] | 0.090 [0.074, 0.110] | 0.101 [0.082, 0.123] | 0.042 [0.012, 0.074] |
| Large-tick hit rate | 78.2% | 74.1% | 66.0% |
| Placebo IC (both groups) | ±0.001 | ≤ 0.004 | ≤ 0.005 |

Findings:
1. **Large-tick stocks are an L1-imbalance story.** The univariate imbalance t-stat is 160 (Newey–West) at 1 s.
   Adding OFI, trade flow or depth changes IC by < 0.002. When the spread is pinned at one tick, the only thing
   that can move the mid is a queue emptying, and the relative queue sizes say which one will empty first.
2. **Small-tick stocks need order flow.** L1 imbalance alone gives IC 0.058 at 1 s; adding OFI and trade flow
   gives 0.090 (+55%). With wide spreads, quotes inside the spread move the mid, and flow captures who is doing it.
3. **Depth (levels 2–5) adds essentially nothing** (at most +0.004), consistent with the literature's finding that
   most of the information is at the touch.
4. **Nonlinearity isn't worth it.** Boosted trees are at most 0.003 better than ridge and 0.024 worse at
   large-tick 30 s (they overfit the training stocks).
5. **Newey–West matters.** Overlapping 30 s targets inflate naive t-stats by up to 11×. `tf_10s` at 30 s has naive t = 9.2
   but HAC t = 0.9: "significant" only under the wrong test.
6. **Generalisation comes from stocks, not days.** For large-tick 1 s: training stocks on new days 0.179;
   held-out stocks on training days 0.129; held-out stocks on held-out days 0.128.
7. **R² can mislead in both directions.** At large-tick 1 s, R² on held-out stocks is −0.030 although IC is 0.128.
   The model ranks moves correctly but its size in bps is miscalibrated across price levels (one tick is 2.5 bps on
   a $40 stock and 11 bps on a $9 stock). A per-stock scale (target in ticks) is the obvious fix and is listed as next
   work, not retro-fitted into the locked test.

### RQ2: economics

![Edge by decile](../figures/test_2_edge_by_decile.png)

- Realised moves line up monotonically with predicted moves, decile by decile, on unseen stocks and days. But the
  top decile's average 5 s move in large-tick names is **0.15¢**, against a **0.60¢** half-spread.
- **Strict rule** (trade only if the predicted move ≥ spread + 2 × $0.003 fee): **zero** large-tick trades at any
  horizon. The model never forecasts a move that large, correctly. Small-tick: a handful of trades, net −24 to −27¢.
- **Top-1% rule** (always trades): large-tick gross 0.42–0.56¢ vs cost 1.61¢; small-tick gross 5.8–9.0¢ vs cost
  39–41¢. **Gross edge covers 15–35% of the cost.**
- **Fills fail because the signal points at an empty queue.** At Δ = 0, 73–84% of large-tick attempts fail because
  fewer than 100 shares are displayed on the side we want to take. The signal is strongest exactly when the
  liquidity it tells you to take is almost gone.

**Interpretation:** this is a *maker's* signal. Its economic use is deciding which side to quote, when to cancel
before a queue empties, and when to skew. Valuing that needs a queue-position model, which is out of scope (§8).

### RQ3: latency decay

![Latency decay](../figures/test_3_latency_decay.png)

The signal is computed right after each book event; the outcome is the mid return from *t* + Δ to *t* + Δ + h.

| IC(Δ)/IC(0), locked test | 10 µs | 100 µs | 1 ms | 10 ms | 100 ms | 1 s |
|---|---|---|---|---|---|---|
| Large-tick, h = 1 s | 0.99 | 0.88 | **0.63** | 0.51 | 0.43 | 0.20 |
| Small-tick, h = 1 s | 0.98 | 0.85 | **0.76** | 0.66 | 1.09 | 0.62 |

(Validation: large-tick 0.98 / 0.88 / 0.55 / 0.43 / 0.35 / 0.14.)

- Event-time IC at Δ = 0 is much higher than on the clock grid (0.31 vs 0.13 for large-tick 1 s), because the grid
  mostly samples quiet moments, long after the information arrived.
- In large-tick names **a third to a half of the signal's information is gone within 1 ms**; at 10 µs, 98–99% remains.
  A sub-10 µs system (Hotpath's measured to-wire latency is 3.3 µs) sees essentially all of it; a 1 ms system has
  lost about 40%.
- The economics show the race directly (figure 4): at Δ = 1 ms, **64–73% of large-tick attempts miss because the
  price has already moved**, against 0% at Δ = 0, and gross edge per fill falls from 0.42¢ to 0.25¢.
- **Half-lives are fragile.** The large-tick 1 s half-life is 2.7 ms on validation and 14.5 ms on test, because the
  curve is nearly flat between 10 ms and 1 s, so the 50% crossing point moves a lot. The 1 ms ratio is the stable
  summary.

![Economics vs delay](../figures/test_4_economics_vs_delay.png)

## 6. Robustness

- **Same conclusions on validation and test.** Same ordering of groups and horizons, same "depth/trees add nothing",
  and the same shape of decay curves (TABLES T1–T4, T6–T7).
- **Every held-out stock-day has positive IC** (6/6), except small-tick 30 s (5/6).
- **The placebo is flat** with a retrained model: |IC| ≤ 0.005 on the locked test and ≤ 0.014 on validation (small-tick 30 s, where the real IC is 0.058). Leakage through feature construction would show up here.

## 7. An open question: the small-tick bump at 100 ms

In both validation and test, small-tick IC(Δ) *rises* at Δ = 100 ms before falling again. Hypothesis: "flickering
quotes": the mid jumps right after an event and reverts within ~100 ms, so skipping it removes noise.
**Tested on training data and rejected:** fewer than 2% of mids move by 50 ms and are back by 100 ms. What the
check does show is that for NFLX, AVGO and AMGN the signal correlates *more* with the 0.1–1.1 s move than with the
first 100 ms. That fits the slower OFI and trade-flow features dominating the small-tick model. Unresolved;
reported rather than explained away.

## 8. Limitations

- **One venue.** ITCH is NASDAQ's own book, not the consolidated NBBO. NASDAQ-listed names keep this reasonable,
  but small-tick spreads here (e.g. GOOG ~57 ticks) are wider than the NBBO.
- **Seven days from 2019–2020.** Chronological split, several regimes, but 12-30 is a holiday week. GOOG (test) is
  the sister share class of GOOGL (train), so it is a weaker "unseen" stock.
- **Fill rule is a proxy.** No queue position, no own market impact, displayed size only (hidden liquidity ignored).
  Fees are a flat $0.0030/share per side.
- **Latency is measured on exchange timestamps,** so Δ is "matching engine to matching engine", including any
  network path. It shows how long the *information* is useful, not that a given system would win the race.
- **Targets in bps** make R² sensitive to price level (§5, RQ1, finding 7).

## 9. Next steps

1. **Maker strategy with queue position:** model the queue ahead of you from MBO data and value the signal as
   "cancel before adverse selection". This is the natural economic test of the RQ2 conclusion.
2. Targets in ticks (or per-stock volatility scaling) to fix R² transfer across price levels.
3. More days (the public folder has 2025 files) for regime robustness; the parser already handles them.
4. Run the ridge signal inside Hotpath (my C++ tick-to-trade engine) and reconcile research vs production decisions.

## Reproduce

```bash
make venv build data        # Python env, parser, ~31 GB download
make scan universe events grid
make validation test figures  # 'test' runs once
python -m research.tables   # regenerate docs/TABLES.md
make check                  # 12 tests
```

## References

- R. Cont, A. Kukanov, S. Stoikov (2014). *The price impact of order book events.* J. Financial Econometrics.
- R. Cont, M. Cucuringu, C. Zhang (2021). *Cross-impact of order flow imbalance in equity markets* (multi-level OFI). arXiv:2112.13213.
- M. Gould, J. Bonart (2016). *Queue imbalance as a one-tick-ahead price predictor in a limit order book.*
- W. Newey, K. West (1987). *A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix.*
- NASDAQ TotalView-ITCH 5.0 specification.
