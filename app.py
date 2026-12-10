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
    REF_LOCALISATION,
    auto_sscw_window,
    compensate,
    estimate_spillover,
    guess_fluor,
    pct_positive,
    ref_gene,
    robust_stats,
    gate,
    gate_sscw,
    guess_channel,
    guess_role,
    read_fcs,
    sample_summary,
)
from report import diva_figure, fig_to_bytes, multi_pdf

st.set_page_config(page_title="FACS Analyser", page_icon="🧫", layout="wide")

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
TUBE_RE = re.compile(r"^\s*G\s*(\d+)\s*[-_ ]?\s*#\s*(\d+)\s*-\s*(\d+)(?:\s*#\s*\d+)?\s*$", re.IGNORECASE)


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
st.sidebar.title("Parameters")

uploads = st.sidebar.file_uploader("Upload .fcs files", type=["fcs"], accept_multiple_files=True)
use_example = st.sidebar.checkbox(
    "Use bundled example data", value=False, disabled=not EXAMPLE_DIR.exists()
)

files = {}
for up in uploads or []:
    files[up.name] = up.getvalue()
if use_example and not uploads:
    for p in sorted(EXAMPLE_DIR.glob("*.fcs")):
        files[p.name] = p.read_bytes()

if not files:
    st.title("FACS Analyser")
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
    pos_q = st.number_input("Positive-cell threshold: percentile of background", 90.0, 99.99, 99.0, 0.5,
                            help="A cell is 'positive' if it is brighter than this percentile of the background strain.")
    det_pct = st.number_input("Call 'detected' if % positive cells ≥", 1.0, 100.0, 10.0, 1.0,
                              help="Background itself gives (100 − percentile) % positive cells by definition.")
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
MIN_TUBE_EVENTS = 1000  # tubes below this were aborted / empty; excluded by default


def default_sheet():
    names = list(fcs)
    tubes = {n: fcs[n].tube for n in names}
    role = {}
    for n in names:
        role[n] = guess_role(tubes[n] + " " + n)
        if len(fcs[n].data) < MIN_TUBE_EVENTS and role[n] != "Background":
            role[n] = "Exclude"
    group, fl = {}, {}
    for n in names:
        gene = ref_gene(tubes[n])
        f = "none" if role[n] == "Background" else guess_fluor(tubes[n] + " " + replicate_group(tubes[n]))
        fl[n] = f
        if gene and role[n] in ("Reference", "Exclude"):
            group[n] = f"{gene}-{'mNG' if f == 'GFP' else 'mSc' if f == 'RFP' else '?'}"
        elif role[n] == "Background":
            m = re.search(r"(BY4741|YDK901)", tubes[n].upper().replace(" ", ""))
            group[n] = m.group(1) if m else replicate_group(tubes[n])
        else:
            group[n] = replicate_group(tubes[n])
    # parental strain: ladder strains -> BY4741, constructs -> YDK901 (if those files are present)
    bg_by = next((tubes[n] for n in names if role[n] == "Background" and "BY4741" in tubes[n].upper()), None)
    bg_ydk = next((tubes[n] for n in names if role[n] == "Background" and "YDK901" in tubes[n].upper()), None)
    bgcol = []
    for n in names:
        if role[n] == "Reference" and bg_by:
            bgcol.append(bg_by)
        elif role[n] == "Sample" and bg_ydk:
            bgcol.append(bg_ydk)
        else:
            bgcol.append("auto")
    return pd.DataFrame({"file": names, "tube": [tubes[n] for n in names], "events": [len(fcs[n].data) for n in names],
                         "role": [role[n] for n in names], "group": [group[n] for n in names],
                         "fluorophore": [fl[n] for n in names], "background": bgcol})


if sheet_key not in st.session_state:
    st.session_state[sheet_key] = default_sheet()

first_meta = next(iter(fcs.values())).meta
st.title("FACS Analyser")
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
        "ladder strains (PGK1, ENO2, CDC19, SEM1, MSN5, PDR5, SNQ2 tagged with mNG or mSc); *Sample* = your constructs. "
        "Files in the same **group** are averaged as biological replicates. **Fluorophore** decides which channel is the "
        "reporter channel (GFP/mNG → green, RFP/mSc → red). **Background** chooses the untagged strain subtracted from "
        "this sample. By default the ladder strains use **BY4741** and the constructs use **YDK901** (their parents: "
        "the autofluorescence of each group matches that strain). *auto* averages all Background files, or uses a "
        f"stand-in if none were measured. Tubes with fewer than {MIN_TUBE_EVENTS:,} events (aborted runs) start as *Exclude*."
    )
    sheet = st.data_editor(
        st.session_state[sheet_key],
        key=sheet_key + "_editor",
        hide_index=True,
        width="stretch",
        disabled=["file", "tube", "events"],
        column_config={
            "role": st.column_config.SelectboxColumn(options=["Background", "Reference", "Sample", "Exclude"], required=True),
            "fluorophore": st.column_config.SelectboxColumn(options=["GFP", "RFP", "none"], required=True),
            "background": st.column_config.SelectboxColumn(options=["auto"] + [fcs[n].tube for n in fcs], required=True),
        },
    )
    sheet = sheet.set_index("file")


# keep roles etc. for downstream tabs
roles = sheet["role"].to_dict()
groups = sheet["group"].to_dict()
fluor = sheet["fluorophore"].to_dict()
bg_choice_sheet = sheet["background"].to_dict()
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
    STATF = {"median": np.median, "mean": np.mean,
             "geo_mean": lambda v: float(np.exp(np.log(v[v > 0]).mean())) if (v > 0).any() else np.nan}[stat]
    tube2file = {sheet.loc[f, "tube"]: f for f in sheet.index}
    bg_files = [f for f in active if roles[f] == "Background"]

    # ---------- gated (optionally size-normalised) arrays
    def gated_arrays(n):
        d = fcs[n].data.loc[gates[n].singlet_mask]
        g, r = d[ch_green].values.astype(float), d[ch_red].values.astype(float)
        if size_norm:
            fs = d[ch_fsc_a].values
            g, r = g / fs * np.median(fs), r / fs * np.median(fs)
        return g, r

    raw = {n: gated_arrays(n) for n in active}
    raw_stats = pd.DataFrame({n: {f"green_{stat}": STATF(raw[n][0]), f"red_{stat}": STATF(raw[n][1])} for n in active}).T

    # ---------- 1. spill-over
    st.subheader("1 · Spill-over compensation")
    ref_set = [f for f in active if roles[f] == "Reference"]
    sp_src = raw_stats.loc[ref_set] if len(ref_set) >= 4 else raw_stats
    est_rg, est_gr, sp_info = estimate_spillover(sp_src, fluor, stat)
    c1, c2, c3 = st.columns([1, 1, 2])
    use_comp = c1.checkbox("Compensate spill-over", value=True)
    s_rg = c1.number_input("red → green (mSc into 530/30)", 0.0, 0.5, float(round(est_rg, 5)), 0.0005, format="%.5f",
                           disabled=not use_comp)
    s_gr = c2.number_input("green → red (mNG into 610/20)", 0.0, 0.5, float(round(est_gr, 5)), 0.0005, format="%.5f",
                           disabled=not use_comp)
    with c3:
        for k, nm in (("s_rg", "red → green"), ("s_gr", "green → red")):
            v = sp_info[k]
            st.caption(f"{nm}: {v}" + (" (reference ladder)" if len(ref_set) >= 4 else ""))
        st.caption("The coefficient is the extra signal in the other channel per unit of signal in the reporter channel "
                   "(slope across single-colour strains of one parent strain, so autofluorescence cancels out).")
    comp = {n: (compensate(*raw[n], s_rg, s_gr) if use_comp else raw[n]) for n in active}

    # ---------- 2. background
    st.subheader("2 · Background (autofluorescence) subtraction")

    def bg_sources(n, ci):
        """files used as background for sample n in channel ci (0 green, 1 red), label, is_proxy"""
        choice = bg_choice_sheet.get(n, "auto")
        if choice != "auto" and tube2file.get(choice) in comp:
            return [tube2file[choice]], choice, False
        if bg_files:
            return bg_files, " + ".join(label(b) for b in bg_files), False
        # stand-in: strains of the same role that do NOT carry the fluorophore of this channel
        lacking = "GFP" if ci == 0 else "RFP"
        other = "RFP" if ci == 0 else "GFP"
        pool = [f for f in active if fluor.get(f) == other and roles[f] == roles[n] and groups[f] != groups[n]]
        pool = pool or [f for f in active if fluor.get(f) == other and groups[f] != groups[n]]
        if not pool:
            return [], "none", True
        return pool, "stand-in: " + ", ".join(sorted({groups[p] for p in pool})), True

    if bg_files:
        st.success("Background strains: " + ", ".join(label(b) for b in bg_files) +
                   ". Set a specific strain per sample in the **background** column of tab 1 "
                   "(e.g. YDK901 for constructs and BY4741 for the ladder, if those are the parents).")
    else:
        st.warning("No untagged background strain (BY4741 / YDK901) among the files. A **stand-in background** is used "
                   "instead: for the green channel, strains of the same type that carry only RFP; for the red channel, "
                   "strains that carry only GFP. After compensation these strains contain only autofluorescence in that "
                   "channel. Upload BY4741 / YDK901 from the same session for a proper subtraction.")

    rows = []
    for n in active:
        rr = dict(file=n, tube=label(n), role=roles[n], group=groups[n], fluorophore=fluor.get(n, "none"),
                  ref_gene=ref_gene(label(n)) if roles[n] == "Reference" else None,
                  singlets=int(gates[n].n_singlets))
        for ci, ch in enumerate(("green", "red")):
            v = comp[n][ci]
            stt = robust_stats(v)
            rr[f"{ch}_value"] = STATF(v)
            rr[f"{ch}_rcv"], rr[f"{ch}_cv"] = stt["rcv"], stt["cv"]
            if roles[n] == "Background":
                rr[f"{ch}_bg"], rr[f"{ch}_bgsub"], rr[f"{ch}_pos"], rr[f"{ch}_cv_corr"] = np.nan, np.nan, np.nan, np.nan
                rr["background"], rr["stand_in_bg"] = "-", False
                continue
            srcs, bglabel, proxy = bg_sources(n, ci)
            if srcs:
                bgv = float(np.mean([STATF(comp[b][ci]) for b in srcs]))
                bgmean = float(np.mean([comp[b][ci].mean() for b in srcs]))
                bgsd = float(np.mean([comp[b][ci].std(ddof=1) for b in srcs]))
                pooled = np.concatenate([comp[b][ci] for b in srcs])
                pos, _thr = pct_positive(v, pooled, pos_q)
            else:
                bgv = bgmean = bgsd = 0.0
                pos = np.nan
            rr[f"{ch}_bg"] = bgv
            rr[f"{ch}_bgsub"] = rr[f"{ch}_value"] - bgv
            rr[f"{ch}_pos"] = pos
            msub = v.mean() - bgmean
            rr[f"{ch}_cv_corr"] = np.sqrt(max(v.var(ddof=1) - bgsd ** 2, 0)) / msub if msub > 0 else np.nan
            rr[f"{ch}_bglabel"] = bglabel
            rr["stand_in_bg"] = rr.get("stand_in_bg", False) or proxy
        rows.append(rr)
    res = pd.DataFrame(rows).set_index("file")

    # ---------- 3. reference ladder (colour-matched)
    st.subheader("3 · Reference ladder (colour-matched)")
    refs = res[res.role == "Reference"]
    genes_present = [g for g in ["PGK1", "ENO2", "CDC19", "SEM1", "MSN5", "PDR5", "SNQ2"] if g in set(refs.ref_gene)]
    c1, c2 = st.columns([1, 2])
    norm_gene = c1.selectbox("Normalise to", genes_present or ["(no reference)"],
                             help="GFP samples are divided by <gene>-mNG and RFP samples by <gene>-mSc. "
                                  "Both colours are then expressed in the same unit: '<gene> equivalents'.")
    ref_sig = {}
    for colour, ch in (("GFP", "green"), ("RFP", "red")):
        m = refs[(refs.ref_gene == norm_gene) & (refs.fluorophore == colour)]
        ref_sig[colour] = float(m[f"{ch}_bgsub"].mean()) if len(m) else np.nan
    c2.caption(f"{norm_gene}-mNG (green − bg) = {ref_sig['GFP']:,.0f} a.u. · {norm_gene}-mSc (red − bg) = "
               f"{ref_sig['RFP']:,.0f} a.u. The two references differ because mNG and mScarlet-I are different "
               "proteins measured with different lasers, filters and detector voltages, so green and red a.u. cannot be "
               "compared directly. Each colour must be normalised to its own reference.")

    def own(r, what):
        return r[f"green_{what}"] if r.fluorophore == "GFP" else r[f"red_{what}"] if r.fluorophore == "RFP" else np.nan

    def other(r, what):
        return r[f"red_{what}"] if r.fluorophore == "GFP" else r[f"green_{what}"] if r.fluorophore == "RFP" else np.nan

    nb = res[res.role != "Background"].copy()
    nb["reporter channel"] = nb.fluorophore.map({"GFP": "green", "RFP": "red"}).fillna("-")
    nb["signal − bg"] = nb.apply(lambda r: own(r, "bgsub"), axis=1)
    nb["background used"] = nb.apply(lambda r: r.get("green_bglabel") if r.fluorophore == "GFP" else r.get("red_bglabel"), axis=1)
    nb[f"rel. {norm_gene}"] = nb.apply(lambda r: r["signal − bg"] / ref_sig.get(r.fluorophore, np.nan)
                                       if ref_sig.get(r.fluorophore, 0) and ref_sig.get(r.fluorophore) > 0 else np.nan, axis=1)
    nb["% positive"] = nb.apply(lambda r: own(r, "pos"), axis=1)
    nb["rCV"] = nb.apply(lambda r: own(r, "rcv"), axis=1)
    nb["CV (bg-corr.)"] = nb.apply(lambda r: own(r, "cv_corr"), axis=1)
    nb["detected"] = np.where(nb["% positive"] >= det_pct, "yes", np.where(nb["% positive"].isna(), "?", "no"))
    nb["cross channel"] = nb.fluorophore.map({"GFP": "red", "RFP": "green"}).fillna("-")
    nb["cross − bg"] = nb.apply(lambda r: other(r, "bgsub"), axis=1)
    nb["cross % positive"] = nb.apply(lambda r: other(r, "pos"), axis=1)
    minor = 3 * (100 - pos_q)
    cross_frac = nb["cross − bg"] / nb["signal − bg"].where(nb["signal − bg"] > 0)
    nb["cross / reporter"] = cross_frac
    nb["cross signal"] = np.select(
        [nb["cross % positive"].isna(),
         (nb["cross % positive"] >= det_pct) & (cross_frac.abs() < 0.01),
         nb["cross % positive"] >= det_pct,
         nb["cross % positive"] >= minor],
        ["?", "✅ residual spill-over only (< 1 % of reporter)", "⚠️ detected",
         "⚠️ small subpopulation (carry-over / contamination?)"], "✅ none")

    lad = nb[nb.role == "Reference"].copy()
    if len(lad):
        lad["localisation"] = lad.ref_gene.map(REF_LOCALISATION)
        lad["_o"] = lad.ref_gene.map({g: i for i, g in enumerate(["PGK1", "ENO2", "CDC19", "SEM1", "MSN5", "PDR5", "SNQ2"])})
        lad = lad.sort_values(["_o", "fluorophore"])
        st.dataframe(lad[["tube", "ref_gene", "localisation", "fluorophore", "signal − bg", f"rel. {norm_gene}",
                          "% positive", "rCV"]].round(4), hide_index=True, width="stretch")
        pv = lad.groupby(["ref_gene", "fluorophore"])["signal − bg"].mean().unstack()
        if {"GFP", "RFP"} <= set(pv.columns):
            pv = pv.dropna()
            pv = pv[(pv.GFP > 0) & (pv.RFP > 0)]
            if len(pv):
                pv["loc"] = pv.index.map(REF_LOCALISATION)
                fig = px.scatter(pv.reset_index(), x="GFP", y="RFP", text="ref_gene", color="loc", log_x=True, log_y=True,
                                 labels={"GFP": "mNG: green − bg (a.u.)", "RFP": "mSc: red − bg (a.u.)", "loc": ""})
                fig.update_traces(textposition="top center", marker_size=11)
                if len(pv) >= 2:
                    k = float(np.exp(np.mean(np.log(pv.RFP / pv.GFP))))
                    xs = np.array([pv.GFP.min() / 2, pv.GFP.max() * 2])
                    fig.add_trace(go.Scatter(x=xs, y=k * xs, mode="lines", line=dict(dash="dash", color="grey"),
                                             name=f"mSc = {k:.2f} × mNG"))
                fig.update_layout(title="Ladder check: the same gene tagged with mNG vs mSc", height=420,
                                  margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig, width="stretch")
                st.caption("Each gene should lie on one line: the protein amount is the same and only the reporter "
                           "brightness differs. The slope converts green a.u. to red a.u. A gene off the line "
                           "points to a measurement or strain problem.")

    # ---------- 4. results
    st.subheader("4 · Constructs: reporter-channel signal")
    smp = nb[nb.role == "Sample"]
    show_cols = ["tube", "group", "fluorophore", "reporter channel", "background used", "signal − bg",
                 f"rel. {norm_gene}", "% positive", "detected", "rCV", "CV (bg-corr.)", "singlets"]
    st.dataframe(smp[show_cols].round(4), hide_index=True, width="stretch",
                 column_config={"% positive": st.column_config.NumberColumn(format="%.1f"),
                                "signal − bg": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"% positive = cells brighter than the {pos_q:g}th percentile of the background. "
               f"Background alone gives {100 - pos_q:g} %. 'detected' = % positive ≥ {det_pct:g} %.")

    st.markdown("##### Cross-channel check (should be empty)")
    st.caption(f"A small subpopulation (≥ {3*(100-pos_q):g} % but < {det_pct:g} % positive) usually means cells carried over "
               "from the previous tube, or a contaminated culture. Check the green-vs-red plot in tab 3. Background "
               "thresholds ignore such outlier cells (> 8 robust SD from the median).")
    st.dataframe(nb[["tube", "group", "fluorophore", "cross channel", "cross − bg", "cross / reporter", "cross % positive", "cross signal"]].round(4),
                 hide_index=True, width="stretch",
                 column_config={"cross % positive": st.column_config.NumberColumn(format="%.1f")})

    # ---------- replicate means
    st.subheader("5 · Replicate means (by group)")
    agg = nb.groupby("group").agg(
        role=("role", "first"), fluorophore=("fluorophore", "first"), n=("tube", "count"),
        signal_mean=("signal − bg", "mean"), signal_sd=("signal − bg", "std"),
        rel_mean=(f"rel. {norm_gene}", "mean"), rel_sd=(f"rel. {norm_gene}", "std"),
        pos_mean=("% positive", "mean"), rcv_mean=("rCV", "mean"), rcv_sd=("rCV", "std"),
        cv_corr_mean=("CV (bg-corr.)", "mean"))
    agg = agg.sort_values(["role", "fluorophore", "rel_mean"], ascending=[False, True, False])
    st.dataframe(agg.round(4).rename(columns={"rel_mean": f"rel. {norm_gene} mean", "rel_sd": f"rel. {norm_gene} SD",
                                              "pos_mean": "% positive mean"}), width="stretch")

    # ---------- plots
    st.subheader("Brightness and noise")

    def decade_axis(values):
        """Log axis labelled only at powers of ten, written as plain numbers (0.001, 0.01, 0.1, 1 ...)."""
        v = np.asarray(values, float)
        v = v[np.isfinite(v) & (v > 0)]
        if v.size == 0:
            return dict(type="log")
        lo, hi = int(np.floor(np.log10(v.min()))), int(np.ceil(np.log10(v.max())))
        if hi == lo:
            hi += 1
        vals = [10.0 ** k for k in range(lo, hi + 1)]
        txt = [f"{x:,.0f}" if x >= 1 else f"{x:.{-int(np.floor(np.log10(x)))}f}" for x in vals]
        return dict(type="log", tickvals=vals, ticktext=txt, range=[lo - 0.05, hi + 0.05], minor=dict(showgrid=False))

    compare = st.radio("Compare", ["All samples", "pSyn only", "pTEF1 only"], horizontal=True, key="bn_compare")
    promoter = {"pSyn only": "PSYN", "pTEF1 only": "PTEF1"}.get(compare)

    def keep_group(gname):
        return promoter is None or promoter in str(gname).upper().replace(" ", "")

    a = agg[(agg.rel_mean > 0) & (agg.role == "Sample") & agg.index.map(keep_group)]
    TYPE_ORDER = ["PSYN-GFP", "PTEF1-GFP", "PSYN-RFP", "PTEF1-RFP"]

    def type_rank(gname):
        g = str(gname).upper().replace(" ", "")
        return next((i for i, t in enumerate(TYPE_ORDER) if t in g), len(TYPE_ORDER))

    # order: pSyn-GFP, pTEF1-GFP, pSyn-RFP, pTEF1-RFP; within each type highest -> lowest
    a = a.assign(_t=a.index.map(type_rank)).sort_values(["_t", "rel_mean"], ascending=[True, False])
    pts = nb[(nb[f"rel. {norm_gene}"] > 0) & (nb.role == "Sample") & nb.group.map(keep_group)]
    if a.empty:
        st.info(f"No samples match '{compare}'. Group names must contain 'pSyn' or 'pTEF1'.")
    fig = go.Figure(go.Bar(x=a.index, y=a.rel_mean, error_y=dict(type="data", array=a.rel_sd.fillna(0)),
                           marker_color=[GREEN if f == "GFP" else RED for f in a.fluorophore]))
    fig.add_trace(go.Scatter(x=pts.group, y=pts[f"rel. {norm_gene}"], mode="markers",
                             marker=dict(color="black", size=6), showlegend=False))
    fig.update_xaxes(categoryorder="array", categoryarray=list(a.index))
    lows = (a.rel_mean - a.rel_sd.fillna(0)).clip(lower=a.rel_mean.min() / 2 if len(a) else 1)
    fig.update_layout(title=f"{compare}: reporter signal relative to {norm_gene} ({norm_gene}-mNG for GFP, {norm_gene}-mSc for RFP)",
                      yaxis=decade_axis(np.r_[a.rel_mean.values, pts[f"rel. {norm_gene}"].values, lows.values,
                                              (a.rel_mean + a.rel_sd.fillna(0)).values]),
                      yaxis_title=f"{norm_gene} equivalents", height=520, showlegend=False,
                      xaxis=dict(tickangle=-40, automargin=True), margin=dict(l=10, r=10, t=50, b=120))
    st.plotly_chart(fig, width="stretch")
    p = nb[(nb["signal − bg"] > 0) & (nb.role == "Sample") & (nb[f"rel. {norm_gene}"] > 0) & nb.group.map(keep_group)]
    fig = px.scatter(p, x=f"rel. {norm_gene}", y="rCV", color="fluorophore", hover_name="tube", hover_data=["group"],
                     color_discrete_map={"GFP": GREEN, "RFP": RED})
    fig.update_traces(marker_size=11)
    fig.update_layout(title=f"{compare}: noise vs intensity (reporter channel)", height=400, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis=decade_axis(p[f"rel. {norm_gene}"].values), xaxis_title=f"{norm_gene} equivalents",
                      yaxis_title="robust CV")
    st.plotly_chart(fig, width="stretch")
    st.caption("Robust CV = (P84 − P16) / 2 / median. The bg-corrected CV removes autofluorescence variance: "
               "√(σ²_sample − σ²_bg) / (μ_sample − μ_bg). Near background, noise values are not meaningful.")

    # ---------- export
    st.subheader("Export")
    out = nb.copy()
    out["normalised to"] = norm_gene
    out["spillover red->green"], out["spillover green->red"] = (s_rg, s_gr) if use_comp else (0.0, 0.0)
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
* **Spill-over compensation:** mScarlet-I gives a small signal in the green channel (and mNG in the red channel).
  The coefficients come from the brightest minus the dimmest single-colour strain and are removed cell by cell.
* **Background subtraction:** per sample, the chosen statistic (default median) of its untagged parent strain
  (BY4741 or YDK901; set it in the *background* column) is subtracted in each channel. Without an untagged strain, a stand-in is used:
  strains carrying only the other fluorophore, which after compensation contain only autofluorescence in that channel.
* **Detection:** % of cells above the chosen percentile of the background distribution. The opposite channel of a
  single-colour construct should stay at background level ("cross-channel check").
* **Relative intensity:** GFP samples ÷ <gene>-mNG and RFP samples ÷ <gene>-mSc (both background-subtracted). Green
  and red arbitrary units are not comparable (different protein, laser, filter and PMT voltage), but the same gene tagged with
  either colour gives the same protein abundance. Both colours are therefore expressed as "<gene> equivalents".
* **Noise:** CV = σ/μ; robust CV = (P84 − P16)/2/median; autofluorescence-corrected CV removes background variance.
  Size normalisation (÷ FSC-A) reduces extrinsic noise from cell-size differences.

### Tips
* Measure background strains and the reference ladder in the **same session** as your samples.
* mScarlet-type RFPs can spill slightly into the green channel. Check the green-vs-red plot of the red-only strains.
"""
    )
