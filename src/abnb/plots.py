"""Charts (static PNGs for the README and summary). One style for every figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import FIGURES  # noqa: E402

# Validated categorical order (blue, orange, aqua, ...); grays for reference lines.
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "violet": "#6a4ce2",
     "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"],
    "ytick.color": C["ink2"], "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False,
})


def _qlabels(idx):
    return [f"Q{p.quarter}'{str(p.year)[2:]}" for p in idx]


def _pct(ax, axis="y", decimals=0):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=9, color=C["ink"])
    ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.5)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _spread(ys, min_gap):
    """Push label positions apart vertically so that neighbours are at least min_gap apart."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for i in range(1, len(order)):
        prev, cur = order[i - 1], order[i]
        out[cur] = max(out[cur], out[prev] + min_gap)
    return out


def naive_vs_reported(f: pd.DataFrame, corrected: bool = False):
    """Fig 1: panel Y/Y growth vs reported growth (the core problem, and the correction)."""
    d = f.loc["2023Q1":]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    series = [("panel_raw", "Review panel, raw (11 cities)", C["orange"]),
              ("revenue_x", "Revenue ex-FX (reported)", C["blue"]),
              ("nights", "Nights booked (reported)", C["aqua"])]
    if corrected:
        series.insert(1, ("panel", "Review panel, corrected (10 cities ex-Tokyo)", C["violet"]))
    ends = []
    for col, label, color in series:
        y = np.exp(d[col]) - 1
        ax.plot(x, y, color=color)
        last = y.last_valid_index()
        xe, ye = x[d.index.get_loc(last)], y[last]
        ax.plot([xe], [ye], "o", ms=5, color=color, mec="white", mew=1.5)
        ends.append((xe, ye, label))
    label_y = _spread([e[1] for e in ends], 0.03)
    for (xe, ye, label), ly in zip(ends, label_y):
        ax.annotate(label, (xe, ye), xytext=(len(d) - 0.4, ly), va="center", fontsize=9,
                    color=C["ink"], arrowprops=dict(arrowstyle="-", color=C["grid"], lw=0.8))
    ax.set_xticks(x[::2], _qlabels(d.index)[::2])
    _pct(ax)
    ax.set_ylim(bottom=0)
    ax.set_xlim(-0.5, len(d) + 5.5)
    title = ("Correcting for delisted listings (and dropping Tokyo) closes the gap" if corrected
             else "The raw review panel grows 2-3x faster than Airbnb")
    ax.set_title(title, pad=10)
    ax.set_ylabel("Y/Y growth")
    ax.text(0, -0.17, "Quarterly Y/Y growth. Panel: Inside Airbnb reviews, 11 cities ex-NYC, Sep 2026 "
            "snapshots; Q3'26 omitted (incomplete).", transform=ax.transAxes, fontsize=8, color=C["ink2"])
    return save(fig, "fig1_panel_vs_reported" + ("_corrected" if corrected else ""))


def hazard(curve, lo, hi):
    """Fig: survival of a review by age, pooled and single-city range, and the Y/Y bias."""
    ages = np.linspace(0, 48, 200)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax.fill_between(ages, lo.survival(ages), hi.survival(ages), color=C["blue"], alpha=0.15, lw=0)
    ax.plot(ages, curve.survival(ages), color=C["blue"])
    ax.text(47, lo.survival(47), "Lisbon", fontsize=8, ha="right", va="bottom", color=C["ink2"])
    ax.text(47, hi.survival(47), "London", fontsize=8, ha="right", va="top", color=C["ink2"])
    ax.text(30, curve.survival(30) + 0.02, "Pooled (Lisbon, London, LA)", fontsize=8.5, color=C["ink"])
    _pct(ax)
    ax.set_xlabel("Review age at snapshot (months)")
    ax.set_title("Share of reviews still visible, by age", pad=10)
    q = np.arange(2, 44, 3) + 1.5
    ax2.bar(q, curve.yoy_bias(q), width=2.4, color=C["blue"])
    ax2.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    _pct(ax2, decimals=0)
    ax2.set_xlabel("Quarter's age at snapshot (months)")
    ax2.set_title("Upward bias in that quarter's Y/Y growth", pad=10)
    ax2.grid(axis="x", visible=False)
    return save(fig, "fig_survival")


def cohorts(cq: pd.DataFrame):
    """Fig 2: quarterly reviews stacked by listing cohort (year of first review)."""
    p = cq.pivot_table(index="quarter", columns="cohort", values="reviews", aggfunc="sum").fillna(0)
    p = p.loc["2016-01-01":"2026-06-30"]
    # Group old cohorts to keep the stack readable; sequential blue, old = dark.
    groups = {"<=2016": [c for c in p.columns if c <= 2016]}
    groups.update({str(c): [c] for c in p.columns if c > 2016})
    g = pd.DataFrame({k: p[v].sum(axis=1) for k, v in groups.items()})
    cmap = matplotlib.colormaps["Blues"]
    colors = [cmap(0.95 - 0.7 * i / (g.shape[1] - 1)) for i in range(g.shape[1])]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.stackplot(g.index, (g / 1e3).T.values, colors=colors, edgecolor="white", linewidth=0.4)
    ax.set_title("Each year's reviews come mostly from listings that are new that year", pad=10)
    ax.set_ylabel("Reviews per quarter (thousands)")
    handles = [matplotlib.patches.Patch(color=colors[i], label=k) for i, k in enumerate(g.columns)]
    ax.legend(handles=handles[::-1], title="First-review year", fontsize=7.5, title_fontsize=8,
              loc="upper left", ncol=2)
    ax.text(0, -0.14, "Only listings still active in Sep 2026 appear, so delisted listings' reviews are "
            "missing and older quarters are undercounted.", transform=ax.transAxes, fontsize=8,
            color=C["ink2"])
    return save(fig, "fig2_cohorts")


def oos(oos_df: pd.DataFrame, target_label: str, name: str = "fig3_oos"):
    """Fig 3: expanding-window out-of-sample predictions vs actual."""
    d = oos_df
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for col, label, color, ls in [("actual", "Actual", C["ink"], "-"),
                                  ("ols", "Panel (growth OLS)", C["blue"], "-"),
                                  ("naive_last", "Naive: last quarter", C["ink2"], "--")]:
        y = np.exp(d[col]) - 1
        ax.plot(x, y, color=color, ls=ls, lw=2 if col != "naive_last" else 1.5)
        _end_label(ax, x[-1], y.iloc[-1], label, color)
    ax.set_xticks(x, _qlabels(d.index))
    _pct(ax)
    ax.set_xlim(-0.3, len(d) + 1.5)
    ax.set_title(f"Out-of-sample: {target_label}", pad=10)
    ax.set_ylabel("Y/Y growth")
    return save(fig, name)


def distribution(sim: pd.DataFrame, consensus: float, p_above: float):
    """Fig 4: FY2027 revenue distribution, consensus, and exceedance curve."""
    rev = sim["revenue_27"] / 1e3
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    bins = np.linspace(np.percentile(rev, 0.2), np.percentile(rev, 99.8), 70)
    ax.hist(rev, bins=bins, color=C["blue"], alpha=0.85, edgecolor="white", linewidth=0.3)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.3)
    ax.axvline(consensus / 1e3, color=C["ink"], lw=1.5)
    ax.text(consensus / 1e3, top * 1.27, f"consensus ${consensus / 1e3:.1f}bn\n(placeholder) ",
            va="top", ha="right", fontsize=8, color=C["ink"])
    for p in (10, 50, 90):
        v = np.percentile(rev, p)
        ax.plot([v, v], [0, top * 1.05], color=C["ink2"], lw=0.8, ls=":")
        ax.text(v, top * 1.07, f"P{p} ${v:.1f}bn", ha="center", fontsize=7.5, color=C["ink2"])
    ax.set_yticks([])
    ax.set_xlabel("FY2027 revenue ($bn)")
    ax.set_title(f"FY2027 revenue: P(> consensus) = {p_above:.0%}", pad=10)
    ax.grid(axis="y", visible=False)

    xs = np.linspace(rev.min(), rev.max(), 300)
    ex = [(rev > v).mean() for v in xs]
    ax2.plot(xs, ex, color=C["blue"])
    ax2.axvline(consensus / 1e3, color=C["ink"], lw=1.5)
    ax2.plot([consensus / 1e3], [p_above], "o", color=C["blue"], mec="white", mew=1.5, ms=6)
    _pct(ax2)
    ax2.set_xlabel("Revenue threshold ($bn)")
    ax2.set_title("P(FY2027 revenue > threshold)", pad=10)
    return save(fig, "fig4_distribution")


def tornado(t: pd.DataFrame, base_p: float):
    """Fig 5: swing in P(revenue > consensus) across each assumption's range."""
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(t) + 1.2))
    y = np.arange(len(t))
    for i, r in enumerate(t.itertuples()):
        lo, hi = r.p_low - base_p, r.p_high - base_p
        ax.barh(i, lo, left=base_p, color=C["orange"], height=0.6, edgecolor="white")
        ax.barh(i, hi, left=base_p, color=C["blue"], height=0.6, edgecolor="white")
        for p, v in ((r.p_low, r.low), (r.p_high, r.high)):
            right = p >= base_p
            ax.text(p + (0.01 if right else -0.01), i, _fmt(v), ha="left" if right else "right",
                    va="center", fontsize=7.5)
    ax.axvline(base_p, color=C["ink"], lw=1)
    ax.set_yticks(y, [LABELS.get(a, a) for a in t["assumption"]])
    _pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("P(FY2027 revenue > consensus)")
    ax.set_title("What moves the answer: each assumption across its range", pad=10)
    ax.legend(handles=[matplotlib.patches.Patch(color=C["orange"], label="low end of range"),
                       matplotlib.patches.Patch(color=C["blue"], label="high end of range")],
              loc="lower right", fontsize=8)
    lo = min(t["p_low"].min(), t["p_high"].min())
    hi = max(t["p_low"].max(), t["p_high"].max())
    ax.set_xlim(max(0, lo - 0.08), min(1, hi + 0.08))
    return save(fig, "fig5_tornado")


def variance_shares(v: pd.Series):
    """Fig 6: share of Var(log FY2027 revenue) by driver."""
    v = v.drop("(check: sum)").sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.barh(range(len(v)), v.values, color=C["blue"], height=0.6)
    for i, val in enumerate(v.values):
        ax.text(val + 0.01, i, f"{val:.0%}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(v)), v.index)
    _pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, v.max() + 0.12)
    ax.set_title("Where FY2027 revenue uncertainty comes from", pad=10)
    ax.set_xlabel("Share of variance of log revenue")
    return save(fig, "fig6_variance")


LABELS = {
    "fx_mean": "FX effect, mean", "fx_sd": "FX effect, sd", "stays_long_run": "Long-run nights growth",
    "stays_phi": "Persistence of nights growth (phi)", "adr_process_sd": "ADR drift speed",
    "stays_process_sd": "Nights-growth drift speed", "q4_26_revenue_mean_mm": "Q4'26 revenue ($mm)",
    "panel_drift_process_sd": "Panel drift speed", "rho_nights_adr": "Corr(nights, ADR)",
    "use_panel": "Use review panel", "survivorship": "Survival curve (city range)",
    "panel_cities": "Panel cities",
}


def _fmt(v):
    if isinstance(v, str):
        return v
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:g}"


def outside_view(h: pd.DataFrame, fit_borrow, fit_free, prior: dict):
    """Step 2: guidance surprise vs FX move (left) and the Q4'26 prior (right)."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw={"width_ratios": [1, 1.1]})
    ax.axhline(0, color=C["ink2"], lw=0.8)
    ax.scatter(h["fx"], h["s_mid"], s=36, color=C["blue"], edgecolor="white", linewidth=1.2, zorder=3)
    for q in h.index[[0, -1]].tolist() + [h["s_mid"].idxmax()]:
        ax.annotate(q, (h.loc[q, "fx"], h.loc[q, "s_mid"]), xytext=(5, 3), textcoords="offset points",
                    fontsize=7.5, color=C["ink2"])
    xs = np.linspace(min(h["fx"].min(), prior["fx"]["draws"].mean()) - 0.005, h["fx"].max() + 0.005, 50)
    ax.plot(xs, fit_borrow.a + fit_borrow.b * xs, color=C["blue"], lw=1.8)
    ax.plot(xs, fit_free.a + fit_free.b * xs, color=C["ink2"], lw=1.2, ls="--")
    ax.text(xs[-1], fit_borrow.a + fit_borrow.b * xs[-1], f" slope {fit_borrow.b:.2f}\n (within-quarter\n pass-through)",
            fontsize=7.5, va="bottom", color=C["ink"])
    ax.text(xs[-1], fit_free.a + fit_free.b * xs[-1], f" slope {fit_free.b:.2f} (free fit)", fontsize=7.5,
            va="top", color=C["ink2"])
    fxq = prior["fx"]["draws"].mean()
    ax.axvline(fxq, color=C["orange"], lw=1.2)
    ax.text(fxq, ax.get_ylim()[1], " Q4'26 FX move\n since guidance", fontsize=7.5, va="top", color=C["ink"])
    ax.set_xlim(xs[0] - 0.003, xs[-1] + 0.03)
    _pct(ax, decimals=1)
    _pct(ax, "x", decimals=0)
    ax.set_xlabel("FX move, guidance date to quarter end (basket vs USD, avg)")
    ax.set_ylabel("Actual vs guidance midpoint")
    ax.set_title("16 of 16 quarters beat the midpoint", pad=10)

    rev = prior["revenue"]
    g = prior["guide"]
    bins = np.linspace(np.percentile(rev, 0.3), np.percentile(rev, 99.7), 60)
    ax2.hist(rev, bins=bins, color=C["blue"], alpha=0.85, edgecolor="white", linewidth=0.3)
    top = ax2.get_ylim()[1]
    ax2.set_ylim(0, top * 1.25)
    ax2.axvspan(g["guide_low_mm"], g["guide_high_mm"], color=C["grid"], alpha=0.7, zorder=0)
    ax2.text((g["guide_low_mm"] + g["guide_high_mm"]) / 2, top * 1.2, "guidance\nrange", ha="center",
             va="top", fontsize=8, color=C["ink2"])
    ax2.axvline(g["guide_high_mm"], color=C["ink"], lw=1.5)
    ax2.text(g["guide_high_mm"], top * 1.05, f" high end ${g['guide_high_mm']:,.0f}mm\n "
             f"P(above) = {prior['p_above_high']:.0%}", fontsize=8, color=C["ink"])
    ax2.set_yticks([])
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("Q4'26 revenue ($mm)")
    ax2.set_title("Outside-view prior for Q4'26 revenue", pad=10)
    return save(fig, "fig_q4_outside_view")


def checkin_lag(o: pd.DataFrame, rm: pd.DataFrame, scen: pd.DataFrame, guide: pd.Series):
    """Step 3 highlight: out-of-sample test of the check-in lag, and Q4'26 lag scenarios."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(wspace=0.85)
    x = np.arange(len(o))
    series = [("actual", "Actual", C["ink"], "-", 2.2),
              ("lag1", f"Check-in lag model (RMSE {rm.loc['lag1', 'rmse']:.1%})", C["orange"], "-", 1.8),
              ("no_lag", f"No lag (RMSE {rm.loc['no_lag', 'rmse']:.1%})", C["ink2"], ":", 1.4),
              ("outside_view", f"Guidance mid + avg beat (RMSE {rm.loc['outside_view', 'rmse']:.1%})",
               C["blue"], "-", 1.8)]
    for col, label, color, ls, lw in series:
        ax.plot(x, np.expm1(o[col]), color=color, ls=ls, lw=lw, label=label, marker="o", ms=3.5)
    ax.set_xticks(x, o.index)
    _pct(ax)
    ax.set_ylabel("Revenue Y/Y growth")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("Out of sample, guidance beats the lag model", pad=10)

    y = np.arange(len(scen))[::-1]
    ax2.barh(y, scen["revenue_mm"], color=C["orange"], height=0.55)
    for yi, (lbl, r) in zip(y, scen.iterrows()):
        ax2.text(r["revenue_mm"] + 3, yi, f"${r['revenue_mm']:,.0f}mm", va="center", fontsize=8)
    ax2.set_yticks(y, scen.index, fontsize=8)
    lo = scen["revenue_mm"].min() - 60
    ax2.set_xlim(lo, max(scen["revenue_mm"].max(), guide["guide_high_mm"]) + 45)
    ax2.axvspan(guide["guide_low_mm"], guide["guide_high_mm"], color=C["grid"], alpha=0.8, zorder=0)
    ax2.axvline(guide["guide_high_mm"], color=C["ink"], lw=1.2)
    ax2.text(guide["guide_high_mm"], len(scen) - 0.6, " guidance\n high end", fontsize=7.5, va="center")
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("Q4'26 revenue, driver base case ($mm)")
    ax2.set_title("How much Q3'26 GBV (+21%) can lift Q4", pad=10)
    return save(fig, "fig_q4_checkin_lag")


def requirements(summary: pd.DataFrame, q3_nights: float, q3_ex_rnpl: float):
    """Step 4: Q4'26 nights growth needed for each revenue target vs the run-rate."""
    s = summary.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(s))
    h = 0.36
    ax.barh(y + h / 2, s["nights_needed_at_guided_take"], height=h, color=C["blue"],
            label="at guided take rate ('up slightly', +0.5%)")
    ax.barh(y - h / 2, s["nights_needed_at_model_adr_take"], height=h, color=C["orange"],
            label="at the model's take-rate drift (-0.9%)")
    for yi, (_, r) in zip(y, s.iterrows()):
        ax.text(r["nights_needed_at_guided_take"] + 0.002, yi + h / 2, f"{r['nights_needed_at_guided_take']:.1%}",
                va="center", fontsize=7.5)
        ax.text(r["nights_needed_at_model_adr_take"] + 0.002, yi - h / 2,
                f"{r['nights_needed_at_model_adr_take']:.1%}", va="center", fontsize=7.5)
    labels = [f"{n}\n${r['target_mm']:,.0f}mm" for n, r in s.iterrows()]
    ax.set_yticks(y, labels, fontsize=8)
    run = s["model_nights"].iloc[0]
    for v, txt, ls in ((run, f"run-rate {run:.1%}", "-"), (q3_ex_rnpl, f"Q3'26 ex-RNPL {q3_ex_rnpl:.1%}", ":"),
                       (q3_nights, f"Q3'26 reported {q3_nights:.1%}", "--")):
        ax.axvline(v, color=C["ink"], lw=1, ls=ls)
        ax.text(v, len(s) - 0.35, txt, rotation=90, fontsize=7.5, va="top", ha="right", color=C["ink"])
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    _pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(q3_nights, s[["nights_needed_at_guided_take", "nights_needed_at_model_adr_take"]].max().max()) + 0.03)
    ax.set_xlabel("Q4'26 nights growth needed (ADR ex-FX +2.8%, FX as of today)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("What each Q4'26 revenue target requires", pad=10)
    return save(fig, "fig_q4_requirements")
