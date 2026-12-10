"""
Yeast reporter FACS analyser (Streamlit)

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from facs_core import (
    GateParams,
    analyse,
    gate,
    guess_channel,
    guess_role,
    ladder_fit,
    read_fcs,
    sample_summary,
)

st.set_page_config(page_title="Yeast Reporter FACS Analyser", page_icon="🧫", layout="wide")

GREEN = "#2a9d4b"
RED = "#d1495b"
GREY = "#9aa0a6"
EXAMPLE_DIR = Path(__file__).parent / "example_data"
MIN_EVENTS = 10_000
OD_RANGE = (0.3, 0.8)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_fcs_bytes(b: bytes, name: str):
    return read_fcs(b, name=name)


def asinh(x, cof):
    return np.arcsinh(np.asarray(x, float) / cof)


def asinh_ticks(cof, vmax=262144):
    vals = [0, 100, 1_000, 10_000, 100_000]
    vals = [v for v in vals if v <= vmax]
    vals = [-100] + vals if cof <= 300 else vals
    return [asinh(v, cof) for v in vals], [f"{v:,}" if abs(v) < 1000 else f"{v/1000:g}k" for v in vals]


def replicate_group(tube: str) -> str:
    t = tube.replace("-#", " #").strip()
    t = re.sub(r"[-_ ]\d+$", "", t) if re.search(r"#\s*\d+[-_ ]\d+$", t) else t
    return t


def fmt_int(n):
    return f"{int(n):,}"


# --------------------------------------------------------------------------------------
# Sidebar: data input & settings
# --------------------------------------------------------------------------------------
st.sidebar.title("🧫 FACS Analyser")
st.sidebar.caption("S. cerevisiae synthetic reporter constructs, FACS Canto")

uploads = st.sidebar.file_uploader("Upload .fcs files", type=["fcs"], accept_multiple_files=True)
use_example = st.sidebar.checkbox(
    "Use bundled example data", value=not uploads and EXAMPLE_DIR.exists(), disabled=not EXAMPLE_DIR.exists()
)

files = {}
for up in uploads or []:
    files[up.name] = up.getvalue()
if use_example and not uploads:
    for p in sorted(EXAMPLE_DIR.glob("*.fcs")):
        files[p.name] = p.read_bytes()

if not files:
    st.title("Yeast Reporter FACS Analyser")
    st.info("Upload one or more FCS files in the sidebar to start (background strains, reference ladder and samples from the same session).")
    st.markdown(
        """
**What this app does**
1. Reads FCS 2.0/3.0/3.1 files (e.g. BD FACS Canto exports)
2. Gates intact cells on FSC-A / SSC-A and excludes doublets on FSC-H / FSC-A
3. Reports green (488 nm → 530/30) and red (561 nm → 610/20) fluorescence per sample
4. Subtracts autofluorescence from untagged background strains (BY4741, YDK901)
5. Expresses signals relative to the reference strains (e.g. PGK1-/MSN5-tagged ladder)
6. Quantifies cell-to-cell noise (CV, robust CV, autofluorescence-corrected CV)
7. Checks the protocol: ≥ 10,000 gated events, OD600 0.3–0.8, same medium and growth phase
"""
    )
    st.stop()

fcs = {}
errors = []
for name, b in files.items():
    try:
        fcs[name] = load_fcs_bytes(b, name)
    except Exception as e:  # noqa: BLE001
        errors.append(f"{name}: {e}")
for e in errors:
    st.sidebar.error(e)
if not fcs:
    st.stop()

all_channels = sorted({c for f in fcs.values() for c in f.channels}, key=lambda c: next(iter(fcs.values())).channels.index(c) if c in next(iter(fcs.values())).channels else 999)

with st.sidebar.expander("Channels", expanded=False):
    def pick(label, kind):
        g = guess_channel(all_channels, kind)
        return st.selectbox(label, all_channels, index=all_channels.index(g) if g in all_channels else 0)

    ch_fsc_a = pick("FSC-A (size)", "fsc_a")
    ch_fsc_h = pick("FSC-H (singlets)", "fsc_h")
    ch_ssc_a = pick("SSC-A (granularity)", "ssc_a")
    ch_green = pick("Green: 488 nm, 530/30", "green")
    ch_red = pick("Red: 561 nm, 610/20", "red")

with st.sidebar.expander("Gating", expanded=True):
    fsc_min = st.number_input("FSC-A minimum (debris)", 0.0, 200000.0, 15000.0, 1000.0)
    ssc_min = st.number_input("SSC-A minimum (debris)", 0.0, 200000.0, 5000.0, 1000.0)
    dens = st.slider("Main-population density gate (fraction of events kept)", 0.50, 1.00, 0.90, 0.01,
                     help="Keeps the densest FSC/SSC region that holds this fraction of events. 1.00 disables it.")
    sing = st.slider("Singlet gate width (± robust SD of FSC-H/FSC-A)", 1.0, 6.0, 3.0, 0.25)
    sing_lower = st.checkbox("Only cut low FSC-H/FSC-A (doublets)", value=False)

with st.sidebar.expander("Analysis", expanded=True):
    stat = st.radio("Population statistic", ["median", "mean", "geo_mean"], horizontal=True,
                    help="The median is robust to outliers and recommended for intensity comparisons.")
    size_norm = st.checkbox("Normalise fluorescence to cell size (÷ FSC-A)", value=False,
                            help="Removes part of the extrinsic (cell-size) noise. Changes the noise metrics.")
    cof = st.number_input("Display: arcsinh cofactor", 10, 2000, 150, 10)

gp = GateParams(fsc_a=ch_fsc_a, fsc_h=ch_fsc_h, ssc_a=ch_ssc_a, fsc_min=fsc_min, ssc_min=ssc_min,
                density_fraction=dens, singlet_mad=sing, singlet_use_lower_only=sing_lower)


@st.cache_data(show_spinner=False)
def run_gate(name: str, _df: pd.DataFrame, key: str, gp_tuple):
    return gate(_df, GateParams(*gp_tuple))


gp_tuple = (gp.fsc_a, gp.fsc_h, gp.ssc_a, gp.fsc_min, gp.ssc_min, gp.sat_max, gp.density_fraction,
            gp.singlet_mad, gp.singlet_use_lower_only)
gates = {}
for n, f in fcs.items():
    key = hashlib.md5(files[n][:4096] + str(len(files[n])).encode()).hexdigest()
    gates[n] = run_gate(n, f.data, key, gp_tuple)

summary = pd.DataFrame(
    [sample_summary(fcs[n], gates[n], ch_green, ch_red, ch_fsc_a, size_norm) for n in fcs]
).set_index("file")

# --------------------------------------------------------------------------------------
# Session-state sample sheet
# --------------------------------------------------------------------------------------
sheet_key = "sheet_" + hashlib.md5("|".join(sorted(fcs)).encode()).hexdigest()
if sheet_key not in st.session_state:
    st.session_state[sheet_key] = pd.DataFrame(
        {
            "file": list(fcs),
            "tube": [fcs[n].tube for n in fcs],
            "role": [guess_role(fcs[n].tube + " " + n) for n in fcs],
            "group": [replicate_group(fcs[n].tube) for n in fcs],
            "OD600": [np.nan] * len(fcs),
            "medium": ["SC"] * len(fcs),
            "growth phase": ["mid-exponential"] * len(fcs),
            "notes": [""] * len(fcs),
        }
    )

first_meta = next(iter(fcs.values())).meta
st.title("Yeast Reporter FACS Analyser")
st.caption(
    f"Experiment **{first_meta.get('EXPERIMENT NAME', '-')}** · date {first_meta.get('$DATE', '-')} · "
    f"cytometer {first_meta.get('$CYT', '-')} · {len(fcs)} files · green = `{ch_green}` · red = `{ch_red}`"
)

tab_sheet, tab_gate, tab_fl, tab_res, tab_help = st.tabs(
    ["1 · Samples & metadata", "2 · Gating", "3 · Fluorescence", "4 · Results", "Method notes"]
)

# --------------------------------------------------------------------------------------
# Tab 1: sample sheet
# --------------------------------------------------------------------------------------
with tab_sheet:
    st.subheader("Sample sheet")
    st.write(
        "Assign each file a **role**. *Background* = untagged strains (BY4741, YDK901); *Reference* = "
        "strains of known intensity (ladder); *Sample* = your constructs. Files in the same **group** are "
        "averaged as biological replicates. Record OD600, medium and growth phase for every measurement."
    )
    sheet = st.data_editor(
        st.session_state[sheet_key],
        key=sheet_key + "_editor",
        hide_index=True,
        width="stretch",
        disabled=["file", "tube"],
        column_config={
            "role": st.column_config.SelectboxColumn(options=["Background", "Reference", "Sample", "Exclude"], required=True),
            "OD600": st.column_config.NumberColumn(min_value=0.0, max_value=5.0, step=0.01, format="%.2f"),
            "growth phase": st.column_config.SelectboxColumn(
                options=["mid-exponential", "early exponential", "late exponential", "diauxic", "stationary"]),
        },
    )
    sheet = sheet.set_index("file")

    # ---- protocol checks
    st.subheader("Protocol checks")
    checks = []
    for f, r in sheet.iterrows():
        if r.role == "Exclude":
            continue
        n = summary.loc[f, "singlets"]
        if n < MIN_EVENTS:
            checks.append(("⚠️", r.tube, f"only {fmt_int(n)} gated single cells (protocol asks for ≥ {MIN_EVENTS:,})"))
        if pd.isna(r.OD600):
            checks.append(("ℹ️", r.tube, "OD600 not recorded"))
        elif not OD_RANGE[0] <= r.OD600 <= OD_RANGE[1]:
            checks.append(("⚠️", r.tube, f"OD600 {r.OD600:.2f} outside mid-exponential window {OD_RANGE[0]}–{OD_RANGE[1]}"))
        if r["growth phase"] != "mid-exponential":
            checks.append(("⚠️", r.tube, f"growth phase is '{r['growth phase']}', not mid-exponential"))
    used = sheet[sheet.role != "Exclude"]
    if used["medium"].nunique() > 1:
        checks.append(("⚠️", "all", f"samples were grown in different media: {', '.join(used['medium'].unique())}"))
    if (sheet.role == "Background").sum() == 0:
        checks.append(("❗", "all", "no Background strain (BY4741 / YDK901) assigned, so autofluorescence cannot be subtracted"))
    if (sheet.role == "Reference").sum() == 0:
        checks.append(("❗", "all", "no Reference strain assigned, so results cannot be expressed relative to the ladder"))
    dates = {fcs[f].meta.get("$DATE") for f in used.index}
    if len(dates) > 1:
        checks.append(("⚠️", "all", f"files come from different dates/sessions: {', '.join(sorted(map(str, dates)))}"))
    if checks:
        st.dataframe(pd.DataFrame(checks, columns=["", "sample", "issue"]), hide_index=True, width="stretch")
    else:
        st.success("All protocol checks passed.")

# keep roles etc. for downstream tabs
roles = sheet["role"].to_dict()
groups = sheet["group"].to_dict()
active = [f for f in fcs if roles.get(f) != "Exclude"]


def label(f):
    return sheet.loc[f, "tube"]


# --------------------------------------------------------------------------------------
# Tab 2: gating
# --------------------------------------------------------------------------------------
with tab_gate:
    st.subheader("Gating summary")
    gtab = summary[["tube", "total_events", "cells", "singlets", "pct_singlets_of_total", "fsc_median"]].copy()
    gtab.insert(1, "role", gtab.index.map(roles))
    gtab["≥10k gated"] = np.where(gtab.singlets >= MIN_EVENTS, "✅", "⚠️")
    st.dataframe(
        gtab.rename(columns={"pct_singlets_of_total": "% singlets", "fsc_median": "median FSC-A"}),
        width="stretch", hide_index=True,
        column_config={"% singlets": st.column_config.NumberColumn(format="%.1f"),
                       "median FSC-A": st.column_config.NumberColumn(format="%.0f")},
    )

    sel = st.selectbox("Inspect sample", list(fcs), format_func=label)
    f, g = fcs[sel], gates[sel]
    d = f.data
    rng = np.random.default_rng(0)
    idx = rng.choice(len(d), min(len(d), 15000), replace=False)
    status = np.where(g.singlet_mask, "single cell", np.where(g.cells_mask, "doublet", "debris / outside"))

    c1, c2 = st.columns(2)
    with c1:
        dd = pd.DataFrame({"FSC-A": d[ch_fsc_a].values[idx], "SSC-A": d[ch_ssc_a].values[idx], "gate": status[idx]})
        dd = dd[(dd["FSC-A"] > 0) & (dd["SSC-A"] > 0)]
        fig = px.scatter(dd, x="FSC-A", y="SSC-A", color="gate", log_x=True, log_y=True, opacity=0.35,
                         color_discrete_map={"single cell": "#1f6feb", "doublet": "#f0a202", "debris / outside": GREY},
                         category_orders={"gate": ["single cell", "doublet", "debris / outside"]})
        fig.update_traces(marker_size=3)
        fig.update_layout(title="Gate 1 · intact cells (FSC-A vs SSC-A)", height=430, legend_title=None,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        dd = pd.DataFrame({"FSC-A": d[ch_fsc_a].values[idx], "FSC-H": d[ch_fsc_h].values[idx], "gate": status[idx]})
        dd = dd[dd.gate != "debris / outside"]
        fig = px.scatter(dd, x="FSC-A", y="FSC-H", color="gate", opacity=0.35,
                         color_discrete_map={"single cell": "#1f6feb", "doublet": "#f0a202"})
        fig.update_traces(marker_size=3)
        xm = np.array([0, float(dd["FSC-A"].quantile(0.999)) if len(dd) else 1])
        for k, nm in ((g.ratio_lo, "lower"), (g.ratio_hi, "upper")):
            if np.isfinite(k):
                fig.add_trace(go.Scatter(x=xm, y=k * xm, mode="lines", line=dict(dash="dash", color="black", width=1),
                                         name=f"{nm} ratio {k:.2f}", showlegend=False))
        fig.update_layout(title="Gate 2 · singlets (FSC-H vs FSC-A)", height=430, legend_title=None,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    st.caption(
        f"{fmt_int(g.total)} events → {fmt_int(g.n_cells)} intact cells → **{fmt_int(g.n_singlets)} single cells** "
        f"({100*g.n_singlets/max(g.total,1):.1f} %). Singlet window FSC-H/FSC-A = {g.ratio_lo:.2f}–{g.ratio_hi:.2f}."
    )

# --------------------------------------------------------------------------------------
# Tab 3: fluorescence distributions
# --------------------------------------------------------------------------------------
with tab_fl:
    st.subheader("Single-cell fluorescence distributions (gated singlets)")
    default_sel = active[: min(8, len(active))]
    chosen = st.multiselect("Samples", list(fcs), default=default_sel, format_func=label)
    if chosen:
        tv, tt = asinh_ticks(cof)
        cols = st.columns(2)
        for col, ch, title in ((cols[0], ch_green, "Green · 488 → 530/30"), (cols[1], ch_red, "Red · 561 → 610/20")):
            fig = go.Figure()
            for i, fname in enumerate(chosen):
                v = fcs[fname].data.loc[gates[fname].singlet_mask, ch].values
                if size_norm:
                    fs = fcs[fname].data.loc[gates[fname].singlet_mask, ch_fsc_a].values
                    v = v / fs * np.median(fs)
                x = asinh(v, cof)
                hist, edges = np.histogram(x, bins=200, range=(asinh(-500, cof), asinh(262144, cof)))
                hist = hist / max(hist.max(), 1)
                fig.add_trace(go.Scatter(x=(edges[:-1] + edges[1:]) / 2, y=hist, mode="lines", name=label(fname),
                                         line=dict(width=1.6, dash="dot" if roles[fname] == "Background" else
                                                   "dash" if roles[fname] == "Reference" else "solid")))
            fig.update_layout(title=title, height=420, xaxis=dict(tickvals=tv, ticktext=tt, title="fluorescence (a.u., arcsinh scale)"),
                              yaxis_title="normalised count", margin=dict(l=10, r=10, t=50, b=10), legend=dict(font_size=10))
            col.plotly_chart(fig, width="stretch")
        st.caption("Solid = samples · dashed = reference ladder · dotted = background strains. Curves are normalised to their mode.")

        st.markdown("##### Green vs red (spectral spill-over check)")
        sc = st.selectbox("Sample", chosen, format_func=label, key="scat")
        m = gates[sc].singlet_mask
        dd = fcs[sc].data.loc[m, [ch_green, ch_red]]
        dd = dd.sample(min(len(dd), 10000), random_state=0)
        fig = go.Figure(go.Histogram2d(x=asinh(dd[ch_green], cof), y=asinh(dd[ch_red], cof), nbinsx=120, nbinsy=120,
                                       colorscale="Viridis", zmin=1))
        fig.update_layout(height=420, xaxis=dict(tickvals=tv, ticktext=tt, title=f"green ({ch_green})"),
                          yaxis=dict(tickvals=tv, ticktext=tt, title=f"red ({ch_red})"), margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------------------
# Tab 4: results
# --------------------------------------------------------------------------------------
with tab_res:
    st.subheader("Background subtraction & reference ladder")
    bg_files = [f for f in active if roles[f] == "Background"]
    ref_files = [f for f in active if roles[f] == "Reference"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Background (autofluorescence)**")
        bg_green = st.multiselect("Green-channel background strains", active, default=bg_files, format_func=label)
        bg_red = st.multiselect("Red-channel background strains", active, default=bg_files, format_func=label)
        if not bg_green or not bg_red:
            st.warning("No background selected for at least one channel, so raw signals are used. Measure BY4741/YDK901 in the same session.")
    with c2:
        st.markdown("**Reference for relative intensity (= 1.0)**")

        def default_ref(colour):
            pref = [f for f in ref_files if ("MNG" if colour == "green" else "MSC") in f.upper() and "PGK1" in f.upper()]
            pref = pref or [f for f in ref_files if ("MNG" if colour == "green" else "MSC") in f.upper()]
            pref = pref or ref_files
            return pref[0] if pref else None

        opts = [None] + active
        rg = default_ref("green")
        rr = default_ref("red")
        ref_green = st.selectbox("Green reference", opts, index=opts.index(rg) if rg in opts else 0,
                                 format_func=lambda f: "(none)" if f is None else label(f))
        ref_red = st.selectbox("Red reference", opts, index=opts.index(rr) if rr in opts else 0,
                               format_func=lambda f: "(none)" if f is None else label(f))

    res = analyse(summary, roles, {"green": bg_green, "red": bg_red}, {"green": ref_green, "red": ref_red}, stat=stat)
    res["group"] = res.index.map(groups)

    with st.expander("Optional: calibrate with known ladder intensities", expanded=False):
        st.write("Enter known intensities (e.g. molecules per cell, or published relative abundance) for reference strains. "
                 "A line through the origin converts background-subtracted signal into these units.")
        lad_df = pd.DataFrame({"file": ref_files, "tube": [label(f) for f in ref_files],
                               "known green": [np.nan] * len(ref_files), "known red": [np.nan] * len(ref_files)})
        lad_df = st.data_editor(lad_df, hide_index=True, disabled=["file", "tube"], key="ladder", width="stretch")
        for ch, colname in (("green", "known green"), ("red", "known red")):
            lad = {r.file: r[colname] for _, r in lad_df.iterrows() if pd.notna(r[colname])}
            fit = ladder_fit(res, ch, lad) if lad else None
            if fit:
                res[f"{ch}_ladder_units"] = res[f"{ch}_bgsub"] * fit[0]
                st.caption(f"{ch}: 1 a.u. = {fit[0]:.4g} ladder units" + (f" (R² = {fit[1]:.3f})" if np.isfinite(fit[1]) else ""))

    # ---- per-file table
    st.subheader("Per-sample results")
    show = res[res.role != "Exclude"]
    cols = ["tube", "role", "group", "singlets",
            f"green_{stat}", "green_bgsub", "green_rel_ref", "green_cv", "green_rcv", "green_cv_corrected",
            f"red_{stat}", "red_bgsub", "red_rel_ref", "red_cv", "red_rcv", "red_cv_corrected"]
    cols += [c for c in res.columns if c.endswith("ladder_units")]
    nice = {f"green_{stat}": f"green {stat}", "green_bgsub": "green − bg", "green_rel_ref": "green rel. ref",
            "green_cv": "green CV", "green_rcv": "green rCV", "green_cv_corrected": "green CV (bg-corr.)",
            f"red_{stat}": f"red {stat}", "red_bgsub": "red − bg", "red_rel_ref": "red rel. ref",
            "red_cv": "red CV", "red_rcv": "red rCV", "red_cv_corrected": "red CV (bg-corr.)"}
    st.dataframe(show[cols].rename(columns=nice).round(3), width="stretch", hide_index=True)

    # ---- replicate aggregation
    st.subheader("Replicate means (by group)")
    num = ["green_bgsub", "green_rel_ref", "green_rcv", "green_cv_corrected", "red_bgsub", "red_rel_ref", "red_rcv", "red_cv_corrected"]
    agg = show.groupby("group").agg(
        role=("role", "first"), n=("tube", "count"),
        **{f"{c}_mean": (c, "mean") for c in num}, **{f"{c}_sd": (c, "std") for c in num})
    order = agg.sort_values(["role", "green_bgsub_mean"], ascending=[True, False]).index
    agg = agg.loc[order]
    st.dataframe(agg.round(3), width="stretch")

    # ---- plots
    st.subheader("Brightness and noise")
    metric_mode = st.radio("Intensity axis", ["relative to reference", "background-subtracted a.u."], horizontal=True)
    key = "rel_ref" if metric_mode.startswith("relative") else "bgsub"
    c1, c2 = st.columns(2)
    for col, ch, colr in ((c1, "green", GREEN), (c2, "red", RED)):
        a = agg[[f"{ch}_{key}_mean", f"{ch}_{key}_sd", "role"]].dropna(subset=[f"{ch}_{key}_mean"])
        a = a[a.role != "Background"]
        fig = go.Figure(go.Bar(x=a.index, y=a[f"{ch}_{key}_mean"],
                               error_y=dict(type="data", array=a[f"{ch}_{key}_sd"].fillna(0)),
                               marker_color=[colr if r == "Sample" else GREY for r in a.role]))
        pts = show[show.role != "Background"]
        fig.add_trace(go.Scatter(x=pts.group, y=pts[f"{ch}_{key}"], mode="markers", marker=dict(color="black", size=6),
                                 name="replicate", showlegend=False))
        fig.update_layout(title=f"{ch.capitalize()} intensity ({metric_mode})", height=420, yaxis_type="log",
                          margin=dict(l=10, r=10, t=50, b=10))
        col.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    for col, ch, colr in ((c1, "green", GREEN), (c2, "red", RED)):
        p = show[show.role != "Background"].copy()
        p = p[p[f"{ch}_bgsub"] > 0]
        fig = px.scatter(p, x=f"{ch}_bgsub", y=f"{ch}_rcv", color="role", hover_name="tube", log_x=True,
                         color_discrete_map={"Sample": colr, "Reference": GREY})
        fig.update_traces(marker_size=10)
        fig.update_layout(title=f"{ch.capitalize()}: noise vs intensity", height=380,
                          xaxis_title="background-subtracted intensity (a.u.)", yaxis_title="robust CV",
                          margin=dict(l=10, r=10, t=50, b=10))
        col.plotly_chart(fig, width="stretch")
    st.caption("Robust CV = (84th − 16th percentile) / 2 / median, which is less sensitive to outliers than the CV. "
               "The bg-corrected CV removes autofluorescence variance: √(σ²_sample − σ²_bg) / (μ_sample − μ_bg).")

    # ---- downloads
    st.subheader("Export")
    meta_cols = sheet[["OD600", "medium", "growth phase", "notes"]]
    out = res.join(meta_cols)
    out["gating"] = (f"FSC-A>{fsc_min:g}, SSC-A>{ssc_min:g}, density {dens:.2f}, singlet ±{sing:g} rSD"
                     + (", size-normalised" if size_norm else ""))
    out["statistic"] = stat
    c1, c2, c3 = st.columns(3)
    c1.download_button("Per-sample results (CSV)", out.to_csv().encode(), "facs_results_per_sample.csv", "text/csv")
    c2.download_button("Replicate means (CSV)", agg.to_csv().encode(), "facs_results_replicates.csv", "text/csv")
    gated_sel = st.selectbox("Gated single-cell events for", list(fcs), format_func=label, key="dl_sel")
    ev = fcs[gated_sel].data.loc[gates[gated_sel].singlet_mask, [ch_fsc_a, ch_fsc_h, ch_ssc_a, ch_green, ch_red]]
    c3.download_button(f"Gated events: {label(gated_sel)} (CSV)", ev.to_csv(index=False).encode(),
                       f"gated_{Path(gated_sel).stem}.csv", "text/csv")

# --------------------------------------------------------------------------------------
# Method notes
# --------------------------------------------------------------------------------------
with tab_help:
    st.markdown(
        f"""
### Protocol implemented
* **Gate 1, intact cells:** events above the FSC-A / SSC-A debris thresholds and below saturation, then the
  densest connected region in log(FSC-A) × log(SSC-A) holding the chosen fraction of events (default 90 %).
* **Gate 2, singlets:** doublets have a lower FSC-H / FSC-A ratio. Events within ± *k* robust SD
  (1.4826 × MAD) of the median ratio are kept.
* **Channels:** green = `{ch_green}` (488 nm, 530/30), red = `{ch_red}` (561 nm, 610/20). Canto float data are linear.
* **Background subtraction:** the chosen statistic (default median) of the untagged strain(s) (BY4741, YDK901) is
  subtracted per channel. Several background strains are averaged.
* **Relative intensity:** background-subtracted signal ÷ background-subtracted signal of the reference strain.
  Optionally, calibrate against a ladder of known intensities (least-squares line through the origin).
* **Noise:** CV = σ/μ; robust CV = (P84 − P16)/2/median; autofluorescence-corrected CV removes background variance.
  Size normalisation (÷ FSC-A) reduces extrinsic noise from cell-size differences.
* **QC:** ≥ {MIN_EVENTS:,} gated events, OD600 {OD_RANGE[0]}–{OD_RANGE[1]}, mid-exponential phase, one medium, one session.

### Tips
* Keep all strains in the same growth phase. Autofluorescence and expression change with growth phase.
* Measure background strains and the reference ladder in the **same session** as your samples.
* mScarlet-type RFPs can spill slightly into the green channel. Check the green-vs-red plot of the red-only strains.
"""
    )
