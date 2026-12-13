"""Charts (static PNGs for the README and notebook). One style for every figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import BREAK_PP, FIGURES, PARTIAL_DROP, EXPANSION_TOL  # noqa: E402

# Validated categorical order (blue, orange, aqua, violet); grays for context.
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "violet": "#6a4ce2",
     "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6", "ctx": "#c8c8c8"}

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


def _spread(ys, min_gap):
    """Push label positions apart vertically so that neighbours are at least min_gap apart."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for i in range(1, len(order)):
        prev, cur = order[i - 1], order[i]
        out[cur] = max(out[cur], out[prev] + min_gap)
    return out


def _note(ax, text, y=-0.16):
    ax.text(0, y, text, transform=ax.transAxes, fontsize=8, color=C["ink2"], va="top")


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _lines(ax, d, series, label_gap=0.025):
    """Plot Y/Y series (log growth, shown as %) with direct labels at the right end."""
    x = np.arange(len(d))
    ends = []
    for col, label, color, style in series:
        y = np.exp(d[col]) - 1
        ax.plot(x, y, color=color, ls=style)
        last = y.last_valid_index()
        xe, ye = x[d.index.get_loc(last)], y[last]
        ax.plot([xe], [ye], "o", ms=5, color=color, mec="white", mew=1.5)
        ends.append((xe, ye, label))
    for (xe, ye, label), ly in zip(ends, _spread([e[1] for e in ends], label_gap)):
        ax.annotate(label, (xe, ye), xytext=(len(d) - 0.4, ly), va="center", fontsize=9,
                    color=C["ink"], arrowprops=dict(arrowstyle="-", color=C["grid"], lw=0.8))
    ax.set_xticks(x[::2], _qlabels(d.index)[::2])
    ax.set_xlim(-0.5, len(d) - 0.5)
    _pct(ax)


def headline(s: pd.DataFrame, n_all: int, n_panel: int, start="2023Q1"):
    """Lead chart: raw panel vs corrected panel vs reported nights, Y/Y."""
    d = s.loc[start:]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    _lines(ax, d, [("raw_all", f"Review panel, raw ({n_all} cities)", C["orange"], "-"),
                   ("corrected", f"Review panel, corrected ({n_panel} cities)", C["blue"], "-"),
                   ("nights", "Nights booked (reported)", C["ink"], "--")], label_gap=0.03)
    ax.set_ylim(0, None)
    ax.set_title("Raw review counts overstate growth by 15-30pp; corrected, they track nights", pad=10)
    ax.set_ylabel("Y/Y growth")
    _note(ax, "Inside Airbnb review counts, Sep 2026 snapshot. Corrected = survivorship-adjusted, "
              "cities failing the coverage test removed.\nReported nights & experiences booked "
              "from Airbnb shareholder letters (Y/Y available from Q1'24).")
    return save(fig, "fig1_headline")


def raw_signal(s: pd.DataFrame, n_all: int, start="2023Q1"):
    """Section 2: the raw panel next to reported nights, before any correction."""
    d = s.loc[start:]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    _lines(ax, d, [("raw_all", f"Review panel, raw ({n_all} cities)", C["orange"], "-"),
                   ("nights", "Nights booked (reported)", C["ink"], "--")], label_gap=0.03)
    ax.set_ylim(0, None)
    ax.set_title("Raw reviews say Airbnb grows 20-45% a year; reported nights say 7-12%", pad=10)
    ax.set_ylabel("Y/Y growth")
    return save(fig, "fig2_raw_signal")


def cohorts(cq: pd.DataFrame):
    """Section 3: quarterly reviews stacked by listing cohort (year of first review)."""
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
    _note(ax, "Only listings still active in Sep 2026 appear, so delisted listings' reviews are "
              "missing and older quarters are undercounted.", y=-0.1)
    return save(fig, "fig3_cohorts")


def break_test(dev: pd.DataFrame, flagged):
    """Section 4, Rule 1: each city's raw Y/Y minus the median of the other cities."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(dev))
    ax.axhspan(-BREAK_PP, BREAK_PP, color=C["grid"], alpha=0.5, lw=0)
    for c in dev.columns:
        if c not in flagged:
            ax.plot(x, dev[c], color=C["ctx"], lw=1)
    colors = [C["orange"], C["violet"]]
    for c, col in zip(flagged, colors):
        ax.plot(x, dev[c], color=col)
        ax.annotate(c.replace("-", " ").title(), (x[-1], dev[c].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=C["ink"])
    ax.text(0, BREAK_PP - 0.02, f"±{BREAK_PP * 100:.0f}pp threshold", fontsize=8, va="top",
            color=C["ink2"])
    ax.text(0, -0.2, "Other cities", fontsize=8, color=C["ink2"])
    ax.set_xticks(x[::2], _qlabels(dev.index)[::2])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f}pp"))
    ax.set_title("Rule 1: two cities break from the rest of the panel", pad=10)
    ax.set_ylabel("City Y/Y minus median of other cities")
    return save(fig, "fig4_break_test")


def snapshot_test(pairs: pd.DataFrame):
    """Section 4, Rules 2-3: change in old-month review counts between consecutive snapshots."""
    p = pairs.copy()
    cities = list(dict.fromkeys(p["city"]))[::-1]
    yy = {c: i for i, c in enumerate(cities)}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axvspan(-PARTIAL_DROP, EXPANSION_TOL, color=C["grid"], alpha=0.5, lw=0)
    style = {"ok": (C["ink2"], "o"), "expansion": (C["orange"], "^"),
             "partial scrape: s2 dropped": (C["blue"], "v"),
             "contraction (current snapshot)": (C["violet"], "s")}
    labels = {"ok": "Passes", "expansion": "Rule 2: counts rise (coverage expansion)",
              "partial scrape: s2 dropped": "Rule 3: partial scrape, snapshot dropped",
              "contraction (current snapshot)": "Rule 2: current snapshot falls >15%"}
    for res, g in p.groupby("result"):
        col, mk = style[res]
        ax.plot(g["old_month_change"], g["city"].map(yy), mk, ms=8, color=col, mec="white",
                mew=1.5, ls="none", label=labels[res])
    ax.set_yticks(range(len(cities)), [c.replace("-", " ").title() for c in cities])
    ax.grid(axis="y", visible=False)
    _pct(ax, "x")
    ax.set_xlabel("Change in review count of months >12 months old, snapshot to next snapshot (median)")
    ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("Rules 2-3: past months should only lose reviews, slowly", pad=40)
    return save(fig, "fig5_snapshot_test")


def survival(curve, loco: dict):
    """Section 4: survival of a review by age (pooled + leave-one-city-out range) and Y/Y bias."""
    ages = np.linspace(0, 60, 240)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    s = np.array([c.survival(ages) for c in loco.values()])
    ax.fill_between(ages, s.min(0), s.max(0), color=C["blue"], alpha=0.15, lw=0)
    ax.plot(ages, curve.survival(ages), color=C["blue"])
    ax.text(32, curve.survival(32) + 0.04, f"Pooled ({len(curve.cities)} cities)", fontsize=8.5,
            color=C["ink"])
    ax.text(12, s.min(0)[48] - 0.08, "Band: curves fitted leaving\none city out", fontsize=8,
            color=C["ink2"], va="top")
    _pct(ax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Review age at snapshot (months)")
    ax.set_title("Share of reviews still visible, by age", pad=10)
    q = np.arange(2, 44, 3) + 1.5
    ax2.bar(q, curve.yoy_bias(q), width=2.4, color=C["blue"])
    ax2.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    _pct(ax2)
    ax2.set_xlabel("Quarter's age at snapshot (months)")
    ax2.set_title("Upward bias in that quarter's Y/Y growth", pad=10)
    ax2.grid(axis="x", visible=False)
    return save(fig, "fig6_survival")


def vintages(v: pd.DataFrame):
    """Section 6: point-in-time check. Each snapshot's freshest quarter, raw vs corrected."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(v))
    for col, label, color, mk in [("raw", "Raw panel, as of that snapshot", C["orange"], "o"),
                                  ("corrected", "Corrected panel, as of that snapshot", C["blue"], "o"),
                                  ("nights", "Nights booked (reported later)", C["ink"], "_")]:
        y = np.exp(v[col]) - 1
        ax.plot(x, y, mk, ms=9 if mk == "o" else 18, mew=1.5 if mk == "o" else 2.5, color=color,
                mec="white" if mk == "o" else color, ls="none", label=label)
    for i, r in v.iterrows():
        ax.annotate(f"{np.exp(r['corrected']) - 1:.1%}", (i, np.exp(r["corrected"]) - 1),
                    xytext=(10, 0), textcoords="offset points", va="center", fontsize=8, color=C["ink"])
    labels = [f"{r.vintage} snapshot\n{_qlabels([pd.Period(r.quarter)])[0]} · {r.cities} cities"
              for r in v.itertuples()]
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlim(-0.5, len(v) - 0.5)
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    _pct(ax)
    ax.set_ylabel("Y/Y growth of the latest full quarter")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=3)
    ax.set_title("Point in time: each snapshot's newest quarter, read when it was fresh", pad=28)
    return save(fig, "fig7_vintages")
