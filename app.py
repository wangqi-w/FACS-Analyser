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
    auto_sscw_window,
    gate,
    gate_sscw,
    guess_channel,
    guess_role,
    ladder_fit,
    read_fcs,
    sample_summary,
)
from report import diva_figure, fig_to_bytes, multi_pdf

st.set_page_config(page_title="Yeast Reporter FACS Analyser", page_icon="🧫", layout="wide")

GREEN = "#2a9d4b"
RED = "#d1495b"
GREY = "#9aa0a6"
EXAMPLE_DIR = Path(__file__).parent / "example_data"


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


CONSTRUCT_NAMES = {1: "pSyn-GFP", 2: "pTEF1-GFP", 3: "pSyn-RFP", 4: "pTEF1-RFP"}
TUBE_RE = re.compile(r"^\s*G\s*(\d+)\s*[-_ ]?\s*#\s*(\d+)\s*-\s*(\d+)\s*$", re.IGNORECASE)


def replicate_group(tube: str) -> str:
    # "G<team> #<construct>-<replicate>" (case-insensitive; "G1-#2-1" also accepted)
    m = TUBE_RE.match(tube)
    if m and int(m.group(2)) in CONSTRUCT_NAMES:
        return f"G{int(m.group(1))} {CONSTRUCT_NAMES[int(m.group(2))]}"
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
2. Gates single cells on the SSC-W count histogram (FACSDiva-style P1), or on FSC-A/SSC-A plus FSC-H/FSC-A
3. Reports green (488 nm → 530/30) and red (561 nm → 610/20) fluorescence per sample
4. Subtracts autofluorescence from untagged background strains (BY4741, YDK901)
5. Expresses signals relative to the reference strains (e.g. PGK1-/MSN5-tagged ladder)
6. Quantifies cell-to-cell noise (CV, robust CV, autofluorescence-corrected CV)
7. Exports FACSDiva-style report pages (PNG / PDF) for every sample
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
    ch_ssc_w = st.selectbox("SSC-W (P1 gate)", all_channels,
                            index=all_channels.index("SSC-W") if "SSC-W" in all_channels else 0)
    ch_green = pick("Green: 488 nm, 530/30", "green")
    ch_red = pick("Red: 561 nm, 610/20", "red")

with st.sidebar.expander("Gating", expanded=True):
    strategy = st.radio("Gate strategy", ["SSC-W window (P1)", "FSC/SSC + singlet (auto)"],
                        help="SSC-W window reproduces the FACSDiva P1 gate on the SSC-W count histogram.")
    gate_name = "P1"
    if strategy.startswith("SSC-W"):
        win_mode = st.radio("SSC-W window", ["Same for all samples", "Auto-detect per sample"],
                            help="Auto-detect finds the main (single-cell) SSC-W peak of each sample and stops at the valley.")
        c_lo, c_hi = st.columns(2)
        w_lo = c_lo.number_input("P1 lower", 0.0, 262144.0, 61000.0, 500.0, disabled=win_mode != "Same for all samples")
        w_hi = c_hi.number_input("P1 upper", 0.0, 262144.0, 73000.0, 500.0, disabled=win_mode != "Same for all samples")
        st.caption("Doublets and budding cells have a larger SSC-W and form the second peak.")
    st.markdown("**FSC/SSC + singlet settings**" if strategy.startswith("SSC-W") else "")
    fsc_min = st.number_input("FSC-A minimum (debris)", 0.0, 200000.0, 15000.0, 1000.0)
    ssc_min = st.number_input("SSC-A minimum (debris)", 0.0, 200000.0, 5000.0, 1000.0)
    dens = st.slider("Main-population density gate (fraction of events kept)", 0.50, 1.00, 0.90, 0.01,
                     help="Keeps the densest FSC/SSC region that holds this fraction of events. 1.00 disables it.")
    sing = st.slider("Singlet gate width (± robust SD of FSC-H/FSC-A)", 1.0, 6.0, 3.0, 0.25)
    sing_lower = st.checkbox("Only cut low FSC-H/FSC-A (doublets)", value=False)
    if strategy.startswith("SSC-W"):
        st.caption("These settings apply only to the FSC/SSC + singlet strategy.")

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
windows = {}
for n, f in fcs.items():
    if strategy.startswith("SSC-W"):
        if win_mode == "Same for all samples":
            lo, hi = w_lo, w_hi
        else:
            lo, hi = auto_sscw_window(f.data[ch_ssc_w].values)
        windows[n] = (lo, hi)
        gates[n] = gate_sscw(f.data, ch_ssc_w, lo, hi)
    else:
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
        }
    )

first_meta = next(iter(fcs.values())).meta
st.title("Yeast Reporter FACS Analyser")
st.caption(
    f"Experiment **{first_meta.get('EXPERIMENT NAME', '-')}** · date {first_meta.get('$DATE', '-')} · "
    f"cytometer {first_meta.get('$CYT', '-')} · {len(fcs)} files · green = `{ch_green}` · red = `{ch_red}`"
)

tab_sheet, tab_gate, tab_fl, tab_res, tab_rep, tab_help = st.tabs(
    ["1 · Samples", "2 · Gating", "3 · Fluorescence", "4 · Results", "5 · Report (FACSDiva-style)", "Method notes"]
)

# --------------------------------------------------------------------------------------
# Tab 1: sample sheet
# --------------------------------------------------------------------------------------
with tab_sheet:
    st.subheader("Sample sheet")
    st.write(
        "Assign each file a **role**. *Background* = untagged strains (BY4741, YDK901); *Reference* = "
        "strains of known intensity (ladder); *Sample* = your constructs. Files in the same **group** are "
        "averaged as biological replicates."
    )
    sheet = st.data_editor(
        st.session_state[sheet_key],
        key=sheet_key + "_editor",
        hide_index=True,
        width="stretch",
        disabled=["file", "tube"],
        column_config={
            "role": st.column_config.SelectboxColumn(options=["Background", "Reference", "Sample", "Exclude"], required=True),
        },
    )
    sheet = sheet.set_index("file")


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
    sscw_mode = strategy.startswith("SSC-W")
    gtab = summary[["tube", "total_events", "singlets", "pct_singlets_of_total", "fsc_median"]].copy()
    gtab.insert(1, "role", gtab.index.map(roles))
    if sscw_mode:
        gtab.insert(3, "P1 lower", [windows[f][0] for f in gtab.index])
        gtab.insert(4, "P1 upper", [windows[f][1] for f in gtab.index])
        gname, gpct = f"{gate_name} events", f"% {gate_name}"
    else:
        gtab.insert(3, "intact cells", summary["cells"])
        gname, gpct = "single cells", "% single cells"
    st.dataframe(
        gtab.rename(columns={"total_events": "all events", "singlets": gname, "pct_singlets_of_total": gpct,
                             "fsc_median": "median FSC-A"}),
        width="stretch", hide_index=True,
        column_config={gpct: st.column_config.NumberColumn(format="%.1f"),
                       "median FSC-A": st.column_config.NumberColumn(format="%.0f"),
                       "P1 lower": st.column_config.NumberColumn(format="%.0f"),
                       "P1 upper": st.column_config.NumberColumn(format="%.0f")},
    )

    sel = st.selectbox("Inspect sample", list(fcs), format_func=label)
    f, g = fcs[sel], gates[sel]
    d = f.data
    rng = np.random.default_rng(0)
    idx = rng.choice(len(d), min(len(d), 15000), replace=False)

    c1, c2 = st.columns(2)
    if sscw_mode:
        lo, hi = windows[sel]
        with c2:
            w = d[ch_ssc_w].values
            edges = np.linspace(0, 262144, 257)
            h, _ = np.histogram(np.clip(w, 0, 262143), bins=edges)
            ctr = (edges[:-1] + edges[1:]) / 2
            fig = go.Figure()
            fig.add_vrect(x0=lo, x1=hi, fillcolor="rgba(255,0,0,0.12)", line_width=1, line_color="red",
                          annotation_text=gate_name, annotation_position="top left")
            fig.add_trace(go.Bar(x=ctr, y=h, marker_color="#666666", marker_line_width=0, width=edges[1] - edges[0],
                                 name="count"))
            fig.update_layout(title=f"{gate_name} gate on {ch_ssc_w} (count histogram)", height=430, bargap=0,
                              xaxis_title=ch_ssc_w, yaxis_title="Count", showlegend=False,
                              margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        with c1:
            p1 = g.singlet_mask[idx]
            dd = pd.DataFrame({"FSC-A": d[ch_fsc_a].values[idx], "SSC-A": d[ch_ssc_a].values[idx],
                               "gate": np.where(p1, gate_name, "outside " + gate_name)})
            fig = px.scatter(dd, x="FSC-A", y="SSC-A", color="gate",
                             color_discrete_map={gate_name: "red", "outside " + gate_name: "black"},
                             category_orders={"gate": ["outside " + gate_name, gate_name]})
            fig.update_traces(marker_size=2.5)
            fig.update_layout(title=f"FSC-A vs SSC-A ({gate_name} in red)", height=430, legend_title=None,
                              xaxis_range=[0, 262144], yaxis_range=[0, 262144], margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        st.caption(f"{fmt_int(g.total)} events → **{fmt_int(g.n_singlets)} in {gate_name}** "
                   f"({100*g.n_singlets/max(g.total,1):.1f} %). {gate_name} = {ch_ssc_w} {lo:,.0f}–{hi:,.0f}. "
                   "Change the window in the sidebar.")
    else:
        status = np.where(g.singlet_mask, "single cell", np.where(g.cells_mask, "doublet", "debris / outside"))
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
            for k in (g.ratio_lo, g.ratio_hi):
                if np.isfinite(k):
                    fig.add_trace(go.Scatter(x=xm, y=k * xm, mode="lines", line=dict(dash="dash", color="black", width=1),
                                             showlegend=False))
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
    out = res.copy()
    if strategy.startswith("SSC-W"):
        out["gating"] = [f"{gate_name}: {ch_ssc_w} {windows[f][0]:.0f}-{windows[f][1]:.0f}" for f in out.index]
    else:
        out["gating"] = f"FSC-A>{fsc_min:g}, SSC-A>{ssc_min:g}, density {dens:.2f}, singlet ±{sing:g} rSD"
    if size_norm:
        out["gating"] += ", size-normalised"
    out["statistic"] = stat
    c1, c2, c3 = st.columns(3)
    c1.download_button("Per-sample results (CSV)", out.to_csv().encode(), "facs_results_per_sample.csv", "text/csv")
    c2.download_button("Replicate means (CSV)", agg.to_csv().encode(), "facs_results_replicates.csv", "text/csv")
    gated_sel = st.selectbox("Gated single-cell events for", list(fcs), format_func=label, key="dl_sel")
    ev = fcs[gated_sel].data.loc[gates[gated_sel].singlet_mask, list(dict.fromkeys([ch_fsc_a, ch_fsc_h, ch_ssc_a, ch_ssc_w, ch_green, ch_red]))]
    c3.download_button(f"Gated events: {label(gated_sel)} (CSV)", ev.to_csv(index=False).encode(),
                       f"gated_{Path(gated_sel).stem}.csv", "text/csv")

# --------------------------------------------------------------------------------------
# Tab 5: FACSDiva-style report
# --------------------------------------------------------------------------------------
REP_CH = dict(fsc_a=ch_fsc_a, ssc_a=ch_ssc_a, ssc_w=ch_ssc_w, green=ch_green, red=ch_red)


def gate_bounds(fname):
    return windows.get(fname, (np.nan, np.nan))


@st.cache_data(show_spinner=False, max_entries=64)
def report_png(fname, mask_key, lo, hi, ch_key, _f, _mask):
    return fig_to_bytes(diva_figure(_f, _mask, lo, hi, dict(ch_key), gate_name), "png", 150)


with tab_rep:
    st.subheader("FACSDiva-style report")
    st.write(f"One page per tube: FSC-A vs SSC-A, the {ch_ssc_w} count histogram with the {gate_name} gate, "
             f"green and red histograms of {gate_name}, red vs green, and the population statistics.")
    if not strategy.startswith("SSC-W"):
        st.info("The report draws the SSC-W gate. Switch the sidebar gate strategy to 'SSC-W window (P1)'. "
                "Until then, the report shows the FSC/SSC + singlet population as P1 without gate lines.")
    rsel = st.selectbox("Sample", list(fcs), format_func=label, key="rep_sel")
    lo, hi = gate_bounds(rsel)
    mask = gates[rsel].singlet_mask
    mkey = hashlib.md5(mask.tobytes()).hexdigest()
    png = report_png(rsel, mkey, lo, hi, tuple(REP_CH.items()), fcs[rsel], mask)
    c1, c2 = st.columns([3, 1])
    c1.image(png, width="stretch")
    with c2:
        st.download_button("PNG (this sample)", png, f"report_{Path(rsel).stem}.png", "image/png")
        pdf1 = fig_to_bytes(diva_figure(fcs[rsel], mask, lo, hi, REP_CH, gate_name), "pdf")
        st.download_button("PDF (this sample)", pdf1, f"report_{Path(rsel).stem}.pdf", "application/pdf")
        st.markdown("---")
        which = st.radio("Batch PDF", ["All samples", "Exclude 'Exclude' role"], index=1)
        if st.button("Build PDF report"):
            todo = list(fcs) if which == "All samples" else active
            with st.spinner(f"Rendering {len(todo)} pages…"):
                st.session_state["batch_pdf"] = multi_pdf(
                    diva_figure(fcs[n], gates[n].singlet_mask, *gate_bounds(n), REP_CH, gate_name) for n in todo)
        if "batch_pdf" in st.session_state:
            st.download_button("Download PDF report", st.session_state["batch_pdf"], "facs_report_all_samples.pdf",
                               "application/pdf")

# --------------------------------------------------------------------------------------
# Method notes
# --------------------------------------------------------------------------------------
with tab_help:
    st.markdown(
        f"""
### Protocol implemented
* **SSC-W gate (P1, default):** single cells form the first, narrow peak of the SSC-W count histogram.
  Doublets and budding cells have a wider SSC signal and form the second peak. P1 is a window on this
  histogram, either the same for all samples (FACSDiva-style) or auto-detected per sample (main peak down to the valley).
* **Alternative strategy, gate 1 (intact cells):** events above the FSC-A / SSC-A debris thresholds and below saturation, then the
  densest connected region in log(FSC-A) × log(SSC-A) holding the chosen fraction of events (default 90 %).
* **Alternative strategy, gate 2 (singlets):** doublets have a lower FSC-H / FSC-A ratio. Events within ± *k* robust SD
  (1.4826 × MAD) of the median ratio are kept.
* **Channels:** green = `{ch_green}` (488 nm, 530/30), red = `{ch_red}` (561 nm, 610/20). Canto float data are linear.
* **Background subtraction:** the chosen statistic (default median) of the untagged strain(s) (BY4741, YDK901) is
  subtracted per channel. Several background strains are averaged.
* **Relative intensity:** background-subtracted signal ÷ background-subtracted signal of the reference strain.
  Optionally, calibrate against a ladder of known intensities (least-squares line through the origin).
* **Noise:** CV = σ/μ; robust CV = (P84 − P16)/2/median; autofluorescence-corrected CV removes background variance.
  Size normalisation (÷ FSC-A) reduces extrinsic noise from cell-size differences.

### Tips
* Measure background strains and the reference ladder in the **same session** as your samples.
* mScarlet-type RFPs can spill slightly into the green channel. Check the green-vs-red plot of the red-only strains.
"""
    )
