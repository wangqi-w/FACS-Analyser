"""
report.py - FACSDiva-style per-tube report figures (matplotlib).

Layout per page:
  FSC-A vs SSC-A dot plot (all events black, P1 red) | SSC-W count histogram with P1 gate
  green (488-B-A) histogram of P1                    | red (561-C-A) histogram of P1
  red vs green dot plot (all black, P1 red)          | population hierarchy table
  experiment / tube info with population statistics
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator, LogLocator, NullFormatter  # noqa: E402

P1_COLOR = "#ff0000"
HIST_FILL = "#f08080"
LIN_MAX = 262144
LOG_MIN, LOG_MAX = 10 ** 1.3, 10 ** 5.42

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})


def _frame(ax):
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    ax.tick_params(direction="out", length=4, width=0.7, labelsize=7)


def _lin_axis(ax, which):
    fmt = FuncFormatter(lambda v, _: f"{v/1000:.0f}" if v > 0 else "")
    loc_major, loc_minor = MultipleLocator(50_000), MultipleLocator(10_000)
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(loc_major)
    axis.set_minor_locator(loc_minor)
    axis.set_major_formatter(fmt)
    if which == "x":
        ax.set_xlim(0, LIN_MAX)
        ax.annotate("(x 1,000)", xy=(1, -0.13), xycoords="axes fraction", ha="right", va="top", fontsize=6.5)
    else:
        ax.set_ylim(0, LIN_MAX)
        ax.annotate("(x 1,000)", xy=(-0.13, 1), xycoords="axes fraction", ha="right", va="top", fontsize=6.5, rotation=90)


def _log_axis(ax, which):
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    (ax.set_xlim if which == "x" else ax.set_ylim)(LOG_MIN, LOG_MAX)
    axis.set_major_locator(LogLocator(base=10, numticks=10))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    axis.set_minor_formatter(NullFormatter())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{int(round(np.log10(v)))}$"))


def _clip_log(v):
    return np.clip(np.asarray(v, float), LOG_MIN * 1.01, LOG_MAX / 1.01)


def _dot(ax, x, y, p1, max_pts=30000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(x))
    if len(idx) > max_pts:
        idx = rng.choice(idx, max_pts, replace=False)
    m = p1[idx]
    ax.scatter(x[idx][~m], y[idx][~m], s=0.6, c="black", marker=".", linewidths=0, rasterized=True)
    ax.scatter(x[idx][m], y[idx][m], s=0.6, c=P1_COLOR, marker=".", linewidths=0, rasterized=True)


def _hist_log(ax, v, color=HIST_FILL, edge=P1_COLOR, bins=256):
    edges = np.logspace(np.log10(LOG_MIN), np.log10(LOG_MAX), bins + 1)
    v = np.asarray(v, float)
    h, _ = np.histogram(np.minimum(v[v > LOG_MIN], LOG_MAX / 1.01), bins=edges)  # off-scale low events not drawn
    ax.fill_between(edges[:-1], h, step="post", color=color, alpha=0.9, linewidth=0)
    ax.step(edges[:-1], h, where="post", color=edge, linewidth=0.6)
    ax.set_ylim(0, max(h.max() * 1.08, 1))
    ax.set_ylabel("Count")


def _table(ax, rows, col_labels, col_widths, colors=None, title=None):
    ax.axis("off")
    for s in ("top", "bottom", "left", "right"):
        ax.spines[s].set_visible(True)
    y0 = 0.92
    if title:
        ax.text(0.04, y0, title, fontsize=8.5, va="top", transform=ax.transAxes)
        y0 -= 0.2
    xs = np.cumsum([0.04] + col_widths[:-1])
    for j, lbl in enumerate(col_labels):
        ax.text(xs[j] + (col_widths[j] - 0.02 if j else 0), y0, lbl, ha="right" if j else "left", va="top",
                fontsize=8, transform=ax.transAxes)
    ax.plot([0.03, 0.97], [y0 - 0.1, y0 - 0.1], color="#bbbbbb", lw=0.6, transform=ax.transAxes)
    y = y0 - 0.14
    for i, row in enumerate(rows):
        if i % 2 == 1:
            ax.add_patch(plt.Rectangle((0.03, y - 0.15), 0.94, 0.15, transform=ax.transAxes, color="#ededed", lw=0))
        for j, val in enumerate(row):
            if j == 0 and colors:
                ax.add_patch(plt.Rectangle((xs[0] + (0.04 if i else 0), y - 0.115), 0.035, 0.09,
                                           transform=ax.transAxes, color=colors[i], lw=0))
                ax.text(xs[0] + (0.09 if i else 0.05), y - 0.02, val, va="top", fontsize=8, transform=ax.transAxes)
            else:
                ax.text(xs[j] + col_widths[j] - 0.02, y - 0.02, val, ha="right", va="top", fontsize=8,
                        transform=ax.transAxes)
        y -= 0.16
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=1, color="black"))


def diva_figure(fcs, p1: np.ndarray, gate_lo: float, gate_hi: float, ch: dict, gate_name: str = "P1"):
    """ch: dict with keys fsc_a, ssc_a, ssc_w, green, red."""
    d = fcs.data
    tube = fcs.tube
    spec = fcs.meta.get("$SRC", "")
    title = f"{spec}-{tube}" if spec else tube
    n_all, n_p1 = len(d), int(p1.sum())

    fig = plt.figure(figsize=(8.27, 11.0))  # A4-ish portrait
    fig.text(0.5, 0.975, "FACS report: SSC-W gate", ha="center", fontsize=12)

    # Row 1
    ax = fig.add_axes([0.10, 0.74, 0.33, 0.19])
    _dot(ax, d[ch["fsc_a"]].values, d[ch["ssc_a"]].values, p1)
    _lin_axis(ax, "x"); _lin_axis(ax, "y")
    ax.set_xlabel(ch["fsc_a"], labelpad=1); ax.set_ylabel(ch["ssc_a"])
    ax.set_title(title, fontsize=9, pad=3); _frame(ax)

    ax = fig.add_axes([0.58, 0.74, 0.36, 0.19])
    w = d[ch["ssc_w"]].values
    edges = np.linspace(0, LIN_MAX, 257)
    h, _ = np.histogram(np.clip(w, 0, LIN_MAX - 1), bins=edges)
    ax.fill_between(edges[:-1], h, step="post", color="#666666", linewidth=0)
    ax.step(edges[:-1], h, where="post", color="black", linewidth=0.6)
    ymax = max(h.max() * 1.08, 1)
    ax.set_ylim(0, ymax)
    _lin_axis(ax, "x")
    ax.axvline(gate_lo, color="black", lw=0.9); ax.axvline(gate_hi, color="black", lw=0.9)
    ax.plot([gate_lo, gate_hi], [ymax * 0.53] * 2, color="black", lw=0.9)
    ax.text(gate_lo - LIN_MAX * 0.01, ymax * 0.75, gate_name, ha="right", fontsize=8)
    ax.set_xlabel(ch["ssc_w"], labelpad=1); ax.set_ylabel("Count")
    ax.set_title(title, fontsize=9, pad=3); _frame(ax)

    # Row 2: P1 histograms
    for pos, key in (([0.10, 0.47, 0.33, 0.19], "green"), ([0.58, 0.47, 0.30, 0.19], "red")):
        ax = fig.add_axes(pos)
        _hist_log(ax, d.loc[p1, ch[key]].values)
        _log_axis(ax, "x")
        ax.set_xlabel(ch[key], labelpad=1); ax.set_title(title, fontsize=9, pad=3); _frame(ax)

    # Row 3: red vs green
    ax = fig.add_axes([0.10, 0.225, 0.33, 0.19])
    _dot(ax, _clip_log(d[ch["green"]].values), _clip_log(d[ch["red"]].values), p1)
    _log_axis(ax, "x"); _log_axis(ax, "y")
    ax.set_xlabel(ch["green"], labelpad=1); ax.set_ylabel(ch["red"])
    ax.set_title(title, fontsize=9, pad=3); _frame(ax)

    ax = fig.add_axes([0.50, 0.32, 0.46, 0.10])
    _table(ax,
           [["All Events", f"{n_all:,}", "####", "100.0"],
            [gate_name, f"{n_p1:,}", f"{100*n_p1/max(n_all,1):.1f}", f"{100*n_p1/max(n_all,1):.1f}"]],
           ["Population", "#Events", "%Parent", "%Total"], [0.50, 0.18, 0.15, 0.13],
           colors=["black", P1_COLOR], title=f"Tube:  {tube}")

    # Info + statistics table
    ax = fig.add_axes([0.06, 0.015, 0.60, 0.16])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=1, color="black"))
    info = [("Experiment Name:", fcs.meta.get("EXPERIMENT NAME", "-")), ("Specimen Name:", spec or "-"),
            ("Tube Name:", tube), ("Record Date:", fcs.meta.get("$DATE", "-") + " " + fcs.meta.get("$BTIM", ""))]
    for i, (k, v) in enumerate(info):
        ax.text(0.03, 0.95 - i * 0.09, k, va="top", fontsize=8.5, transform=ax.transAxes)
        ax.text(0.45, 0.95 - i * 0.09, v, va="top", fontsize=8.5, transform=ax.transAxes)
    cols = ["Population", "#Events", "%Parent", f"{ch['green']}\nMedian", f"{ch['red']}\nMedian",
            f"{ch['fsc_a']}\nMean", f"{ch['ssc_a']}\nMean"]
    xs = [0.02, 0.33, 0.45, 0.60, 0.73, 0.86, 0.985]
    yh = 0.38
    for j, c in enumerate(cols):
        ax.text(xs[j], yh, c, ha="left" if j == 0 else "right", va="bottom", fontsize=7.5, transform=ax.transAxes,
                linespacing=1.0)
    ax.plot([0.02, 0.985], [yh - 0.02, yh - 0.02], color="#bbbbbb", lw=0.6, transform=ax.transAxes)
    rows = []
    for nm, m, col in (("All Events", np.ones(n_all, bool), "black"), (gate_name, p1, P1_COLOR)):
        sub = d[m]
        rows.append((nm, col, [f"{m.sum():,}", "####" if nm == "All Events" else f"{100*m.sum()/max(n_all,1):.1f}",
                               f"{np.median(sub[ch['green']]):,.0f}" if len(sub) else "-",
                               f"{np.median(sub[ch['red']]):,.0f}" if len(sub) else "-",
                               f"{sub[ch['fsc_a']].mean():,.0f}" if len(sub) else "-",
                               f"{sub[ch['ssc_a']].mean():,.0f}" if len(sub) else "-"]))
    for i, (nm, col, vals) in enumerate(rows):
        y = yh - 0.05 - i * 0.14
        if i == 1:
            ax.add_patch(plt.Rectangle((0.015, y - 0.14), 0.975, 0.14, transform=ax.transAxes, color="#ededed", lw=0))
        ax.add_patch(plt.Rectangle((0.02, y - 0.12), 0.025, 0.10, transform=ax.transAxes, color=col, lw=0))
        ax.text(0.055, y - 0.01, nm, va="top", fontsize=8, transform=ax.transAxes)
        for j, v in enumerate(vals, start=1):
            ax.text(xs[j], y - 0.01, v, ha="right", va="top", fontsize=8, transform=ax.transAxes)
    return fig


def fig_to_bytes(fig, fmt="png", dpi=200) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def multi_pdf(figs_iter) -> bytes:
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for fig in figs_iter:
            pdf.savefig(fig, dpi=200)
            plt.close(fig)
    return buf.getvalue()
