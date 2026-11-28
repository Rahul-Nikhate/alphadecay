"""Figures for the report, from results/{validation,test}.json.

  python -m research.figures            # uses test.json if present, else validation.json
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402

# Reference categorical palette, slots 1-3 (validated all-pairs), plus neutral inks.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
GRAY = "#9c9c9c"
INK, INK2 = "#191919", "#666666"
GROUP_TITLE = {"large_tick": "Large-tick stocks ($5–40)", "small_tick": "Small-tick stocks ($150–1500)"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 140, "savefig.bbox": "tight",
})


def _cell(stage):
    return "val_trainstocks" if stage == "validation" else "test_heldout_stocks_heldout_days"


def fig_ic(res, stage, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    hs = [str(h) for h in config.HORIZONS_S]
    series = [("ridge_l1_only", "L1 only (imbalance, spread)", C1),
              ("ridge_core", "Core (L1 + OFI + trade flow)", C2),
              ("ridge_core_depth", "Core + depth (levels 2–5)", C3)]
    w = 0.2
    x = np.arange(len(hs))
    for ax, g in zip(axes, ["large_tick", "small_tick"]):
        byh = res["groups"][g]
        for n, (key, label, col) in enumerate(series):
            vals = [byh[h]["models"][_cell(stage)][key]["ic"] for h in hs]
            lo = [byh[h]["models"][_cell(stage)][key]["ic_ci95"][0] for h in hs]
            hi = [byh[h]["models"][_cell(stage)][key]["ic_ci95"][1] for h in hs]
            err = [np.subtract(vals, lo), np.subtract(hi, vals)]
            ax.bar(x + (n - 1.5) * w, vals, w * 0.92, color=col, label=label, yerr=err,
                   error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
        pl = [byh[h]["placebo"]["ic"] for h in hs]
        ax.bar(x + 1.5 * w, pl, w * 0.92, color=GRAY, label="Placebo (shifted targets)")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [f"{h} s" for h in hs])
        ax.set_title(GROUP_TITLE[g], color=INK)
        ax.set_xlabel("Forecast horizon")
    axes[0].set_ylabel("Out-of-sample IC (Spearman)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle(_suptitle(stage, "RQ1: predictability by horizon (95% stock-day bootstrap CI)"), color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_deciles(res, stage, out, h="5"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, g in zip(axes, ["large_tick", "small_tick"]):
        d = res["groups"][g][h]["deciles"]
        q = np.arange(1, len(d["realised_cents"]) + 1)
        hs = np.array(d["half_spread_cents"])
        ax.fill_between(q, -hs, hs, color=GRAY, alpha=0.25, lw=0, label="± half-spread (cost of one crossing)")
        ax.plot(q, d["realised_cents"], color=C1, lw=2, marker="o", ms=5, label="Realised mid move")
        ax.plot(q, d["pred_cents"], color=C2, lw=2, ls="--", label="Predicted move")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(q)
        ax.set_xlabel("Prediction decile (1 = most bearish)")
        ax.set_title(GROUP_TITLE[g], color=INK)
    axes[0].set_ylabel(f"Mean {h} s move (cents/share)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(_suptitle(stage, f"RQ2: does the predicted move clear the spread? (h = {h} s)"), color=INK)
    fig.savefig(out)
    plt.close(fig)


ZERO_POS = 1e3  # delay 0 is drawn at 1 µs on the log axis


def _xpos(lat):
    return np.array([v if v > 0 else ZERO_POS for v in lat], dtype=float)


def _lat_axis(ax):
    ax.set_xscale("log")
    ticks = [ZERO_POS, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10]
    ax.set_xticks(ticks, ["0", "10µs", "100µs", "1ms", "10ms", "100ms", "1s", "10s"])
    ax.minorticks_off()
    for v, lab in [(config.HOTPATH_TO_WIRE_NS, "Hotpath to-wire 3.3µs")]:
        ax.axvline(v, color=GRAY, lw=1, ls=":")
        ax.text(v * 1.15, 0.97, lab, transform=ax.get_xaxis_transform(), color=INK2, fontsize=7, rotation=90,
                va="top")
    ax.set_xlabel("Reaction delay Δ after the book event (log scale; Δ = 0 drawn at left)")


def fig_decay(res, stage, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    cols = {"1": C1, "5": C2, "30": C3}
    for ax, g in zip(axes, ["large_tick", "small_tick"]):
        for h, col in cols.items():
            e = res["events"][g][h]
            ic = np.array(e["ic_by_delay"])
            ax.plot(_xpos(e["latencies_ns"]), ic / ic[0], color=col, lw=2, marker="o", ms=5,
                    label=f"h = {h} s (IC at Δ=0: {ic[0]:.3f})")
        ax.axhline(0.5, color=GRAY, lw=0.8, ls="--")
        ax.axhline(0, color=INK2, lw=0.8)
        _lat_axis(ax)
        ax.set_title(GROUP_TITLE[g], color=INK)
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("IC(Δ) / IC(0)")
    fig.suptitle(_suptitle(stage, "RQ3: how fast the signal's information decays"), color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_economics(res, stage, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
    cols = {"1": C1, "5": C2, "30": C3}
    for c, g in enumerate(["large_tick", "small_tick"]):
        for h, col in cols.items():
            e = res["events"][g][h]
            lat = e["latencies_ns"]
            bt = [e["backtest_top1"][str(d)] for d in lat]
            gross = [b.get("gross_mid_cents", np.nan) for b in bt]
            net = [b.get("net_cents", np.nan) for b in bt]
            fr = [b.get("fill_rate", np.nan) for b in bt]
            axes[0, c].plot(_xpos(lat), net, color=col, lw=2, marker="o", ms=5, label=f"net, h = {h} s")
            axes[0, c].plot(_xpos(lat), gross, color=col, lw=1.2, ls="--", label=f"gross (mid), h = {h} s")
            axes[1, c].plot(_xpos(lat), fr, color=col, lw=2, marker="o", ms=5, label=f"h = {h} s")
        axes[0, c].axhline(0, color=INK2, lw=0.8)
        axes[0, c].set_title(GROUP_TITLE[g], color=INK)
        _lat_axis(axes[1, c])
        axes[1, c].set_ylim(0, 1.02)
    axes[0, 0].set_ylabel("Edge per filled trade (cents/share)")
    axes[1, 0].set_ylabel("Fill rate")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle(_suptitle(stage, "RQ2/RQ3: taker strategy on the top-1% signals, after spread and fees, vs reaction delay"), color=INK)
    fig.savefig(out)
    plt.close(fig)


def _suptitle(stage, s):
    tag = "validation day, training stocks" if stage == "validation" else "LOCKED TEST: held-out stocks × held-out days"
    return f"{s}\n[{tag}]"


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ("test" if (config.RESULTS / "test.json").exists() else "validation")
    res = json.loads((config.RESULTS / f"{stage}.json").read_text())
    config.FIGURES.mkdir(exist_ok=True)
    fig_ic(res, stage, config.FIGURES / f"{stage}_1_ic_by_horizon.png")
    fig_deciles(res, stage, config.FIGURES / f"{stage}_2_edge_by_decile.png")
    fig_decay(res, stage, config.FIGURES / f"{stage}_3_latency_decay.png")
    fig_economics(res, stage, config.FIGURES / f"{stage}_4_economics_vs_delay.png")
    print("figures written to", config.FIGURES)


if __name__ == "__main__":
    main()
