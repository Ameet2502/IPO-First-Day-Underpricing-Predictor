"""
Charts for the README and interview walkthroughs, written to
reports/figures/. Every chart is drawn from the same run's outputs
(model.run's prediction table and evaluation.run_evaluation's results),
so the pictures can never disagree with the printed numbers.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GREY = "#9aa0a6"
ACCENT = "#1a73e8"
RED = "#d93025"
GREEN = "#188038"

plt.rcParams.update({
    "figure.dpi": 140,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "font.size": 9.5,
})


def _fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "= n/a"
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


_WATERMARK: str | None = None


def _save(fig, path: Path) -> Path:
    if _WATERMARK:
        fig.text(0.5, 0.5, _WATERMARK, ha="center", va="center", fontsize=26, color=RED,
                 alpha=0.18, rotation=20, fontweight="bold", zorder=10)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def permutation_chart(evaluation: dict, path: Path) -> Path:
    tests = evaluation["permutation_test"]
    fig, axes = plt.subplots(1, len(tests), figsize=(3.4 * len(tests), 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, r) in zip(axes, tests.items()):
        null = np.asarray(r["null_q2"])
        lo = min(null.min(), r["observed_q2"]) - 0.05
        ax.hist(null, bins=30, range=(lo, max(null.max(), r["observed_q2"]) + 0.05), color=GREY)
        colour = GREEN if r["significant_at_5pct"] else RED
        ax.axvline(r["observed_q2"], color=colour, lw=2)
        ax.axvline(r["null_95th_percentile"], color="black", lw=1, ls="--")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("LOOCV Q2")
        ax.text(0.03, 0.95, f"real Q2 {r['observed_q2']:+.2f}\np {_fmt_p(r['p_value'])}",
                transform=ax.transAxes, va="top", fontsize=9, color=colour)
    axes[0].set_ylabel("shuffled datasets")
    fig.suptitle("Real data vs. 'shuffled' noise: dashed line = 95th percentile of noise",
                 fontsize=10.5, fontweight="bold")
    return _save(fig, path)


def pred_vs_actual_chart(pred_table: pd.DataFrame, path: Path,
                         model: str = "baseline_GPR_ARD") -> Path:
    col = f"pred_{model}"
    lo, hi = f"{col}_90pct_lower", f"{col}_90pct_upper"
    t = pred_table.dropna(subset=[col]).copy()
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    if lo in t and hi in t:
        yerr = np.vstack([t[col] - t[lo], t[hi] - t[col]]).clip(min=0) * 100
        ax.errorbar(t["actual_day1_return"] * 100, t[col] * 100, yerr=yerr, fmt="none",
                    ecolor=GREY, alpha=0.6, lw=1, label="90% conformal interval")
    covered = t.get(f"{col}_90pct_covered", pd.Series(True, index=t.index)).astype(bool)
    ax.scatter(t.loc[covered, "actual_day1_return"] * 100, t.loc[covered, col] * 100,
               color=ACCENT, s=28, zorder=3, label="actual inside interval")
    ax.scatter(t.loc[~covered, "actual_day1_return"] * 100, t.loc[~covered, col] * 100,
               color=RED, s=28, zorder=3, label="actual outside interval")
    t["_err"] = (t["actual_day1_return"] - t[col]).abs()
    label_idx = set(t.nlargest(6, "_err").index) | set(t.nlargest(3, "actual_day1_return").index) \
        | set(t.nsmallest(2, "actual_day1_return").index)
    for _, r in t.loc[sorted(label_idx)].iterrows():
        ax.annotate(r["ticker"], (r["actual_day1_return"] * 100, r[col] * 100), fontsize=7,
                    xytext=(3, 3), textcoords="offset points", color="#3c4043")
    lim = [min(t["actual_day1_return"].min(), t[col].min()) * 100 - 10,
           max(t["actual_day1_return"].max(), t[col].max()) * 100 + 10]
    ax.plot(lim, lim, color="black", lw=0.8, ls=":")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("Actual first-day return (%)")
    ax.set_ylabel("Predicted, out of sample (%)")
    rate = covered.mean()
    # Keep the points readable: wide intervals are clipped at the axis and
    # their typical width is stated instead of drawn off the page.
    ax.set_ylim(lim[0] - 20, lim[1] + 20)
    if lo in t and hi in t:
        med_w = float((t[hi] - t[lo]).median() * 100)
        ax.text(0.99, 0.02, f"90% interval bars clipped at the axes; median width {med_w:,.0f} pts",
                transform=ax.transAxes, ha="right", fontsize=8, color="#5f6368")
    ax.set_title(f"{model}: LOOCV predictions vs. actual ({rate:.0%} inside 90% intervals)")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    return _save(fig, path)


def backtest_chart(evaluation: dict, path: Path, model: str = "baseline_GPR_ARD") -> Path:
    bt = evaluation["allocation_backtest"][model]
    panels = [("Ranking test\n(LOOCV, top half)", bt["cross_sectional_top_half_loocv"]),
              ("Real-time rule\n(walk-forward)", bt["walk_forward_real_time_rule"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (title, b) in zip(axes, panels):
        labels = ["All deals", "Model picks", "Model passes"]
        vals = [b["mean_return_all"], b["mean_return_selected"], b["mean_return_rejected"]]
        vals = [np.nan if v is None else v * 100 for v in vals]
        bars = ax.bar(labels, vals, color=[GREY, ACCENT, "#c6dafc"])
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:+.1f}%",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
        p_txt = _fmt_p(b.get("p_value", float("nan")))
        ax.set_title(f"{title}\n{b['n_selected']}/{b['n_deals']} picked, p {p_txt}", fontsize=9.5)
        ax.axhline(0, color="black", lw=0.6)
    axes[0].set_ylabel("Mean first-day return (%)")
    fig.suptitle(f"Would subscribing only to {model}'s picks have paid? (equal-weighted, "
                 "upper bound)", fontsize=10, fontweight="bold")
    return _save(fig, path)


def walk_forward_chart(evaluation: dict, path: Path) -> Path:
    wf = evaluation["walk_forward"]
    names = [n for n, r in wf.items() if np.isfinite(r.get("r2_os_vs_hist_mean", np.nan))]
    vals = [wf[n]["r2_os_vs_hist_mean"] for n in names]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    bars = ax.barh(names, vals, color=[GREEN if v > 0 else RED for v in vals])
    for bar, v in zip(bars, vals):
        inside = v < 0 and abs(v) > 0.15 * max(abs(x) for x in vals)
        ax.text(v / 2 if inside else v, bar.get_y() + bar.get_height() / 2, f" {v:+.2f} ",
                va="center", ha="center" if inside else ("left" if v >= 0 else "right"),
                fontsize=8.5, color="white" if inside else "black")
    ax.axvline(0, color="black", lw=0.8)
    n_fc = wf[names[0]]["n_forecasts"] if names else 0
    ax.set_xlabel("Out-of-sample R2 vs. expanding historical mean")
    ax.set_title(f"Walk-forward: {n_fc} IPOs, each predicted only from earlier IPOs")
    return _save(fig, path)


def make_all(pred_table: pd.DataFrame, evaluation: dict, out_dir: Path,
             watermark: str | None = None) -> list[Path]:
    """`watermark` stamps every chart (used for --mode seed, whose numbers
    are placeholders, so a seed chart can never be mistaken for a result)."""
    global _WATERMARK
    _WATERMARK = watermark
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        permutation_chart(evaluation, out_dir / "permutation_test.png"),
        pred_vs_actual_chart(pred_table, out_dir / "pred_vs_actual_gpr.png"),
        backtest_chart(evaluation, out_dir / "allocation_backtest.png"),
        walk_forward_chart(evaluation, out_dir / "walk_forward_r2os.png"),
    ]
