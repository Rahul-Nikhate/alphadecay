"""Run the study.

  python -m research.evaluate --stage validation   # train stocks: fit on train days, score on the validation day
  python -m research.evaluate --stage test         # LOCKED: held-out stocks x held-out days; runs once

Every validation run is appended to results/trial_log.csv. The test stage refuses to run if
results/test.json exists; that file records when it was produced.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

from . import config, universe
from .backtest import aggregate, half_life, ic_decay, run_backtest
from .dataset import load_grid
from .features import StockDay
from .io import load
from .modeling import GBT, Ridge, hac_univariate, per_stockday, placebo_targets, summarize

GROUPS = ["large_tick", "small_tick"]
ALPHAS = [0.0, 1e2, 1e4, 1e6]
ALL_FEATURES = config.CORE_FEATURES + [config.DEPTH_FEATURE]


def ycol(h):
    return f"y_{h}s"


def fit_models(train: pd.DataFrame, h: int, alpha: float):
    y = ycol(h)
    return {
        "ridge_core": Ridge(config.CORE_FEATURES, alpha).fit(train, y),
        "ridge_core_depth": Ridge(ALL_FEATURES, alpha).fit(train, y),
        "ridge_l1_only": Ridge(["imb", "spread"], alpha).fit(train, y),
        "gbt_core": GBT(config.CORE_FEATURES).fit(train, y),
    }


def score_models(models, df, h):
    out = {}
    for name, m in models.items():
        out[name] = summarize(per_stockday(df, m.predict(df), ycol(h)))
    return out


def univariate(train, evald, h):
    rows = {}
    for f in ALL_FEATURES:
        hac = hac_univariate(train, f, ycol(h), h)
        sign = np.sign(hac["beta_bps_per_sd"]) or 1.0
        oos = summarize(per_stockday(evald, sign * evald[f].values, ycol(h)))
        rows[f] = {"train_hac": hac, "oos": oos}
    return rows


def placebo(train, evald, h, alpha):
    tr = train.copy()
    ev = evald.copy()
    tr["y_pl"] = placebo_targets(tr, ycol(h), seed=1)
    ev["y_pl"] = placebo_targets(ev, ycol(h), seed=2)
    m = Ridge(config.CORE_FEATURES, alpha).fit(tr, "y_pl")
    return summarize(per_stockday(ev, m.predict(ev), "y_pl"))


def deciles(model, df, h):
    """Realised move (cents) by prediction decile vs the average half-spread (cents)."""
    p = model.predict(df)
    move_c = df[ycol(h)].values / 1e4 * df.mid.values * 100
    half_spread_c = df.spread.values / 2.0
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    d = pd.DataFrame({"q": q, "pred_c": p / 1e4 * df.mid.values * 100, "move_c": move_c, "hs": half_spread_c})
    g = d.groupby("q").mean()
    return {"pred_cents": g.pred_c.round(4).tolist(), "realised_cents": g.move_c.round(4).tolist(),
            "half_spread_cents": g.hs.round(4).tolist()}


RULES = ["cost", "top1"]


def event_study(models_by_gh, days, syms):
    """Backtest and IC decay at event times, for every stock-day, horizon, entry rule and delay."""
    bt = {g: {h: {r: {d: [] for d in config.LATENCIES_NS} for r in RULES} for h in config.HORIZONS_S}
          for g in GROUPS}
    icd = {g: {h: [] for h in config.HORIZONS_S} for g in GROUPS}
    for day in days:
        for sym in syms:
            g = universe.group_of(sym)
            try:
                ev = load(day, sym)
            except FileNotFoundError:
                continue
            sd = StockDay(ev)
            t_all = sd.decision_times()
            for h in config.HORIZONS_S:
                t = t_all[t_all + h * 10**9 + max(config.LATENCIES_NS) <= config.SESSION_END_NS + 600 * 10**9]
                model = models_by_gh[(g, h)]
                pred = model.predict(sd.features(t))
                icd[g][h].append(ic_decay(sd, t, pred, h))
                for rule in RULES:
                    for d in config.LATENCIES_NS:
                        r = run_backtest(sd, t, pred, h, d, rule=rule, top_threshold_bps=model.top1_bps)
                        r.update(day=day, sym=sym)
                        bt[g][h][rule][d].append(r)
            print(f"  events {day} {sym}: {len(t_all)} decision times", flush=True)
    out = {}
    for g in GROUPS:
        out[g] = {}
        for h in config.HORIZONS_S:
            ic_rows = pd.DataFrame(icd[g][h])
            ic_mean = [float(ic_rows[d].mean()) for d in config.LATENCIES_NS]
            entry = {
                "latencies_ns": config.LATENCIES_NS,
                "ic_by_delay": [round(x, 4) for x in ic_mean],
                "ic_half_life_ns": half_life(config.LATENCIES_NS, ic_mean),
                "top1_threshold_bps": round(float(models_by_gh[(g, h)].top1_bps), 4),
            }
            for rule in RULES:
                agg = {str(d): aggregate(bt[g][h][rule][d]) for d in config.LATENCIES_NS}
                gross = [agg[str(d)].get("gross_mid_cents", np.nan) for d in config.LATENCIES_NS]
                entry[f"backtest_{rule}"] = agg
                entry[f"gross_half_life_ns_{rule}"] = half_life(config.LATENCIES_NS, gross)
                entry[f"per_stockday_delay0_{rule}"] = [
                    {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                    for r in bt[g][h][rule][0]
                ]
            out[g][str(h)] = entry
    return out


def run(stage: str, alpha_override=None):
    tr_syms = universe.symbols("train")
    te_syms = universe.symbols("test")
    print("loading training grid ...", flush=True)
    train_all = load_grid(config.TRAIN_DAYS, tr_syms)
    if stage == "validation":
        cells = {"val_trainstocks": (config.VAL_DAYS, tr_syms)}
        event_cell = (config.VAL_DAYS, tr_syms)
    else:
        cells = {
            "test_heldout_stocks_heldout_days": (config.TEST_DAYS, te_syms),
            "test_train_stocks_heldout_days": (config.TEST_DAYS, tr_syms),
            "test_heldout_stocks_train_days": (config.TRAIN_DAYS, te_syms),
        }
        event_cell = (config.TEST_DAYS, te_syms)

    chosen = json.loads((config.RESULTS / "chosen.json").read_text()) if stage == "test" else {}
    res = {"stage": stage, "produced_at": dt.datetime.now().isoformat(timespec="seconds"),
           "train_rows": int(len(train_all)), "groups": {}}
    models_by_gh = {}
    for g in GROUPS:
        train = train_all[train_all.group == g]
        res["groups"][g] = {}
        for h in config.HORIZONS_S:
            print(f"[{stage}] {g} h={h}s", flush=True)
            r = {}
            if stage == "validation":
                evald = load_grid(*cells["val_trainstocks"])
                evald = evald[evald.group == g]
                # choose ridge alpha on the validation day
                by_alpha = {}
                for a in ALPHAS:
                    m = Ridge(config.CORE_FEATURES, a).fit(train, ycol(h))
                    by_alpha[a] = summarize(per_stockday(evald, m.predict(evald), ycol(h)))["ic"]
                alpha = alpha_override if alpha_override is not None else max(by_alpha, key=by_alpha.get)
                r["alpha_search"] = {str(k): v for k, v in by_alpha.items()}
                r["alpha"] = alpha
                chosen[f"{g}/{h}"] = alpha
                models = fit_models(train, h, alpha)
                r["univariate"] = univariate(train, evald, h)
                r["models"] = {"val_trainstocks": score_models(models, evald, h)}
                r["placebo"] = placebo(train, evald, h, alpha)
                r["deciles"] = deciles(models["ridge_core"], evald, h)
            else:
                alpha = chosen[f"{g}/{h}"]
                models = fit_models(train, h, alpha)
                r["alpha"] = alpha
                r["models"] = {}
                for cname, (days, syms) in cells.items():
                    evald = load_grid(days, syms)
                    evald = evald[evald.group == g]
                    r["models"][cname] = score_models(models, evald, h)
                evald = load_grid(*cells["test_heldout_stocks_heldout_days"])
                evald = evald[evald.group == g]
                r["univariate"] = univariate(train, evald, h)
                r["placebo"] = placebo(train, evald, h, alpha)
                r["deciles"] = deciles(models["ridge_core"], evald, h)
            r["ridge_coefficients_bps_per_sd"] = models["ridge_core"].coef_table()
            # pre-declared "top1" entry threshold: 99th percentile of |prediction| on the training grid
            models["ridge_core"].top1_bps = float(np.quantile(np.abs(models["ridge_core"].predict(train)), 0.99))
            models_by_gh[(g, h)] = models["ridge_core"]
            res["groups"][g][str(h)] = r

    print(f"[{stage}] event-time backtest and decay ...", flush=True)
    res["events"] = event_study(models_by_gh, *event_cell)
    return res, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test"], required=True)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    config.RESULTS.mkdir(exist_ok=True)
    out = config.RESULTS / f"{args.stage}.json"
    if args.stage == "test" and out.exists():
        sys.exit(f"refusing: {out} exists. The locked test runs exactly once (produced_at is inside the file).")
    res, chosen = run(args.stage)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    if args.stage == "validation":
        (config.RESULTS / "chosen.json").write_text(json.dumps(chosen, indent=1) + "\n")
        log = config.RESULTS / "trial_log.csv"
        new = not log.exists()
        with log.open("a") as f:
            if new:
                f.write("produced_at,note,group,horizon_s,alpha,val_ic_ridge_core,val_ic_gbt,val_ic_placebo\n")
            for g, byh in res["groups"].items():
                for h, r in byh.items():
                    m = r["models"]["val_trainstocks"]
                    f.write(f"{res['produced_at']},{args.note},{g},{h},{r['alpha']},{m['ridge_core']['ic']},"
                            f"{m['gbt_core']['ic']},{r['placebo']['ic']}\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
