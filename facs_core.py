"""
facs_core.py - FCS parsing, gating and statistics for the yeast reporter FACS workflow.

Pure numpy/scipy, no flow-cytometry dependencies.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage


# --------------------------------------------------------------------------------------
# FCS parsing (FCS 2.0 / 3.0 / 3.1, list mode, float / int / double)
# --------------------------------------------------------------------------------------
@dataclass
class FCSFile:
    name: str
    meta: dict
    channels: list
    data: pd.DataFrame

    @property
    def tube(self) -> str:
        return self.meta.get("TUBE NAME") or self.meta.get("$FIL") or self.name


def _parse_text(raw: bytes) -> dict:
    text = raw.decode("latin-1")
    delim = text[0]
    body = text[1:]
    # Escaped delimiters are doubled; protect them before splitting.
    token = "\x00ESC\x00"
    body = body.replace(delim * 2, token)
    parts = [p.replace(token, delim) for p in body.split(delim)]
    if parts and parts[-1] == "":
        parts = parts[:-1]
    meta = {}
    for k, v in zip(parts[0::2], parts[1::2]):
        meta[k.strip().upper() if k.startswith("$") else k.strip()] = v.strip()
    return meta


def read_fcs(source, name: str | None = None) -> FCSFile:
    """Read an FCS file from a path, bytes or file-like object."""
    if isinstance(source, (bytes, bytearray)):
        buf = bytes(source)
    elif hasattr(source, "read"):
        buf = source.read()
    else:
        with open(source, "rb") as fh:
            buf = fh.read()
        name = name or str(source).split("/")[-1]
    name = name or "sample.fcs"

    version = buf[0:6].decode("ascii", "ignore")
    if not version.startswith("FCS"):
        raise ValueError(f"{name}: not an FCS file")
    t0, t1 = int(buf[10:18]), int(buf[18:26])
    d0 = int(buf[26:34] or 0)
    d1 = int(buf[34:42] or 0)
    meta = _parse_text(buf[t0 : t1 + 1])
    if d0 == 0 and d1 == 0:  # large files keep offsets in TEXT
        d0 = int(meta["$BEGINDATA"])
        d1 = int(meta["$ENDDATA"])

    npar = int(meta["$PAR"])
    ntot = int(meta["$TOT"])
    dtype = meta.get("$DATATYPE", "F").upper()
    byteord = meta.get("$BYTEORD", "1,2,3,4")
    endian = "<" if byteord.startswith("1") else ">"

    names = []
    for i in range(1, npar + 1):
        n = meta.get(f"$P{i}S") or meta.get(f"$P{i}N")
        n = meta.get(f"$P{i}N", n)
        names.append(n)

    raw = buf[d0 : d1 + 1]
    if dtype == "F":
        arr = np.frombuffer(raw, dtype=endian + "f4", count=npar * ntot)
    elif dtype == "D":
        arr = np.frombuffer(raw, dtype=endian + "f8", count=npar * ntot)
    elif dtype == "I":
        bits = {int(meta[f"$P{i}B"]) for i in range(1, npar + 1)}
        if len(bits) != 1:
            raise ValueError("Mixed bit widths in integer FCS files are not supported")
        b = bits.pop()
        arr = np.frombuffer(raw, dtype=endian + {8: "u1", 16: "u2", 32: "u4"}[b], count=npar * ntot)
        arr = arr.astype(float)
        for i in range(npar):  # apply range mask
            r = int(float(meta.get(f"$P{i+1}R", 0)))
            if r and (r & (r - 1)) == 0:
                arr[i::npar] = np.mod(arr[i::npar], r)
    else:
        raise ValueError(f"Unsupported $DATATYPE {dtype}")

    data = pd.DataFrame(arr.reshape(ntot, npar).astype(float), columns=names)
    # Apply $PnE log amplification for integer data (rare on Canto); float data are linear.
    if dtype == "I":
        for i, n in enumerate(names, 1):
            e = meta.get(f"$P{i}E", "0,0").split(",")
            f1, f2 = float(e[0]), float(e[1]) if len(e) > 1 else 0.0
            if f1 > 0:
                r = float(meta[f"$P{i}R"])
                f2 = f2 or 1.0
                data[n] = f2 * 10 ** (f1 * data[n] / r)
    return FCSFile(name=name, meta=meta, channels=names, data=data)


# --------------------------------------------------------------------------------------
# Channel guessing
# --------------------------------------------------------------------------------------
def guess_channel(channels, kind: str) -> str | None:
    pats = {
        "fsc_a": [r"^FSC-A$", r"FSC.*A", r"^FSC"],
        "fsc_h": [r"^FSC-H$", r"FSC.*H"],
        "ssc_a": [r"^SSC-A$", r"SSC.*A", r"^SSC"],
        "green": [r"^488.*B.*-A$", r"FITC.*-A", r"GFP.*-A", r"^488.*-A$", r"530"],
        "red": [r"^561.*C.*-A$", r"PE[- ]?Texas.*-A", r"mCherry.*-A", r"PE-CF594.*-A", r"610", r"^561.*-A$"],
    }[kind]
    for p in pats:
        for c in channels:
            if re.search(p, c, re.I):
                return c
    return None


# --------------------------------------------------------------------------------------
# Gating
# --------------------------------------------------------------------------------------
@dataclass
class GateParams:
    fsc_a: str = "FSC-A"
    fsc_h: str = "FSC-H"
    ssc_a: str = "SSC-A"
    # Gate 1: intact cells. Events between these limits (linear units) ...
    fsc_min: float = 15000.0
    ssc_min: float = 5000.0
    sat_max: float = 262000.0  # drop saturated events
    # ... and inside the highest-density region holding this fraction of events (log FSC/SSC).
    density_fraction: float = 0.90
    # Gate 2: singlets. Keep events whose FSC-H/FSC-A ratio is within +/- n robust SDs of the median.
    singlet_mad: float = 3.0
    singlet_use_lower_only: bool = False


@dataclass
class GateResult:
    total: int
    cells_mask: np.ndarray
    singlet_mask: np.ndarray
    density_threshold: float = np.nan
    ratio_median: float = np.nan
    ratio_lo: float = np.nan
    ratio_hi: float = np.nan
    hist: tuple | None = field(default=None, repr=False)

    @property
    def n_cells(self):
        return int(self.cells_mask.sum())

    @property
    def n_singlets(self):
        return int(self.singlet_mask.sum())


def _density_gate(x, y, fraction, bins=128, sigma=1.5):
    """Return mask of events inside the highest-density contour containing `fraction` of events."""
    lx, ly = np.log10(x), np.log10(y)
    H, xe, ye = np.histogram2d(lx, ly, bins=bins)
    Hs = ndimage.gaussian_filter(H, sigma)
    # Find density level such that events in bins above it sum to `fraction`.
    flat = Hs.ravel()
    order = np.argsort(flat)[::-1]
    counts = H.ravel()[order]
    cum = np.cumsum(counts) / max(counts.sum(), 1)
    k = np.searchsorted(cum, fraction)
    k = min(k, len(order) - 1)
    thr = flat[order[k]]
    keep_bins = Hs >= thr
    # keep only the largest connected region (main population)
    lab, n = ndimage.label(keep_bins)
    if n > 1:
        sizes = ndimage.sum(H, lab, index=range(1, n + 1))
        keep_bins = lab == (1 + int(np.argmax(sizes)))
    ix = np.clip(np.digitize(lx, xe) - 1, 0, bins - 1)
    iy = np.clip(np.digitize(ly, ye) - 1, 0, bins - 1)
    return keep_bins[ix, iy], thr, (keep_bins, xe, ye)


def gate(df: pd.DataFrame, p: GateParams) -> GateResult:
    fa, fh, sa = df[p.fsc_a].values, df[p.fsc_h].values, df[p.ssc_a].values
    base = (fa > p.fsc_min) & (sa > p.ssc_min) & (fa < p.sat_max) & (sa < p.sat_max) & (fh > 0) & (fh < p.sat_max)
    cells = np.zeros(len(df), bool)
    thr, hist = np.nan, None
    if base.sum() > 50:
        if p.density_fraction < 0.999:
            m, thr, hist = _density_gate(fa[base], sa[base], p.density_fraction)
            idx = np.flatnonzero(base)
            cells[idx[m]] = True
        else:
            cells = base
    ratio = np.where(fa > 0, fh / np.where(fa > 0, fa, 1), np.nan)
    r = ratio[cells]
    med = np.nanmedian(r) if r.size else np.nan
    mad = 1.4826 * np.nanmedian(np.abs(r - med)) if r.size else np.nan
    lo, hi = med - p.singlet_mad * mad, med + p.singlet_mad * mad
    if p.singlet_use_lower_only:
        hi = np.inf
    singlets = cells & (ratio >= lo) & (ratio <= hi)
    return GateResult(len(df), cells, singlets, thr, med, lo, hi, hist)


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
def robust_stats(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return dict(mean=np.nan, median=np.nan, sd=np.nan, cv=np.nan, rcv=np.nan, geo_mean=np.nan)
    med = np.median(v)
    mean = v.mean()
    sd = v.std(ddof=1) if v.size > 1 else np.nan
    p16, p84 = np.percentile(v, [15.87, 84.13])
    pos = v[v > 0]
    return dict(
        mean=mean,
        median=med,
        sd=sd,
        cv=sd / mean if mean else np.nan,
        rcv=(p84 - p16) / 2 / med if med else np.nan,
        geo_mean=float(np.exp(np.log(pos).mean())) if pos.size else np.nan,
    )


def sample_summary(fcs: FCSFile, g: GateResult, green: str, red: str, fsc: str, size_normalise: bool) -> dict:
    d = fcs.data[g.singlet_mask]
    out = dict(
        file=fcs.name,
        tube=fcs.tube,
        total_events=g.total,
        cells=g.n_cells,
        singlets=g.n_singlets,
        pct_singlets_of_total=100 * g.n_singlets / max(g.total, 1),
        fsc_median=float(np.median(d[fsc])) if len(d) else np.nan,
    )
    for lbl, ch in (("green", green), ("red", red)):
        v = d[ch].values.copy()
        if size_normalise and len(d):
            v = v / d[fsc].values * np.median(d[fsc].values)
        s = robust_stats(v)
        for k, val in s.items():
            out[f"{lbl}_{k}"] = val
    return out


def analyse(summary: pd.DataFrame, roles: dict, bg_choice: dict, ref_choice: dict, stat: str = "median") -> pd.DataFrame:
    """
    summary: one row per file (index=file name) from sample_summary.
    roles: file -> 'Background' | 'Reference' | 'Sample' | 'Exclude'
    bg_choice: channel -> list of background files (averaged)
    ref_choice: channel -> reference file whose background-subtracted signal = 1.0
    """
    s = summary.copy()
    s["role"] = s.index.map(lambda f: roles.get(f, "Sample"))
    for ch in ("green", "red"):
        bg_files = [f for f in bg_choice.get(ch, []) if f in s.index]
        bg = float(s.loc[bg_files, f"{ch}_{stat}"].mean()) if bg_files else 0.0
        bg_sd = float(s.loc[bg_files, f"{ch}_sd"].mean()) if bg_files else 0.0
        s[f"{ch}_bg"] = bg
        s[f"{ch}_bgsub"] = s[f"{ch}_{stat}"] - bg
        # Noise after removing autofluorescence variance: CV^2 of signal = (var - var_bg)/mean_sub^2
        mean_sub = s[f"{ch}_mean"] - (float(s.loc[bg_files, f"{ch}_mean"].mean()) if bg_files else 0.0)
        var_sub = s[f"{ch}_sd"] ** 2 - bg_sd**2
        s[f"{ch}_cv_corrected"] = np.sqrt(np.clip(var_sub, 0, None)) / mean_sub.where(mean_sub > 0)
        ref = ref_choice.get(ch)
        if ref and ref in s.index and s.loc[ref, f"{ch}_bgsub"] > 0:
            s[f"{ch}_rel_ref"] = s[f"{ch}_bgsub"] / s.loc[ref, f"{ch}_bgsub"]
        else:
            s[f"{ch}_rel_ref"] = np.nan
        # signal / background ratio
        s[f"{ch}_fold_over_bg"] = s[f"{ch}_{stat}"] / bg if bg else np.nan
    return s


def ladder_fit(s: pd.DataFrame, ch: str, ladder: dict) -> tuple[float, float] | None:
    """
    Fit a line through the origin of known reference intensity vs background-subtracted signal.
    ladder: file -> known relative intensity (e.g. molecules/cell or arbitrary units).
    Returns (slope, r2) to convert bg-subtracted signal -> ladder units.
    """
    pts = [(s.loc[f, f"{ch}_bgsub"], v) for f, v in ladder.items() if f in s.index and v is not None and v > 0]
    if len(pts) < 1:
        return None
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    slope = float((x * y).sum() / (x * x).sum())
    if len(pts) > 1:
        ss_res = ((y - slope * x) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    else:
        r2 = np.nan
    return slope, r2


REF_GENES = ["PGK1", "ENO2", "CDC19", "SEM1", "MSN5", "PDR5", "SNQ2"]  # ladder, high -> low per localisation
REF_LOCALISATION = {"PGK1": "cytoplasm", "ENO2": "cytoplasm", "CDC19": "cytoplasm", "SEM1": "nucleus",
                    "MSN5": "nucleus", "PDR5": "plasma membrane", "SNQ2": "plasma membrane"}
BG_STRAINS = ["BY4741", "YDK901"]


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-]", "", text.upper())


def guess_role(name: str) -> str:
    n = _norm(name)
    if any(k in n for k in BG_STRAINS) or any(k in n for k in ("UNTAG", "BLANK", "BACKGROUND", "AUTOFL")):
        return "Background"
    if any(g in n for g in REF_GENES) or "REF" in n:
        return "Reference"
    if "MIX" in n:
        return "Exclude"
    return "Sample"


def guess_fluor(text: str) -> str:
    """GFP-type (mNeonGreen etc.) -> 'GFP'; RFP-type (mScarlet etc.) -> 'RFP'; else 'none'."""
    n = _norm(text)
    if re.search(r"MNG|NEONGREEN|GFP|MEGFP|SFGFP|CLOVER", n):
        return "GFP"
    if re.search(r"MSC|SCARLET|RFP|MCHERRY|TDTOMATO|MKATE|MRUBY", n):
        return "RFP"
    return "none"


def ref_gene(text: str) -> str | None:
    n = _norm(text)
    for g in REF_GENES:
        if g in n:
            return g
    return None


def compensate(g: np.ndarray, r: np.ndarray, s_rg: float, s_gr: float):
    """Two-colour spill-over compensation.
    observed green = g + s_rg * r ;  observed red = r + s_gr * g"""
    det = 1.0 - s_rg * s_gr
    return (g - s_rg * r) / det, (r - s_gr * g) / det


def estimate_spillover(stats: pd.DataFrame, fluor: dict, stat: str = "median"):
    """Estimate spill-over coefficients from single-colour strains (ideally the ladder, all in one parent
    strain). Least-squares slope of the other channel vs the reporter channel across all strains of one
    colour: autofluorescence is a shared offset and drops out. Returns (s_rg, s_gr, info dict)."""
    out, info = {}, {}
    for src, own, other, key in (("RFP", "red", "green", "s_rg"), ("GFP", "green", "red", "s_gr")):
        files = [f for f in stats.index if fluor.get(f) == src]
        if len(files) < 2:
            out[key], info[key] = 0.0, "fewer than 2 single-colour strains, so not estimated"
            continue
        x = stats.loc[files, f"{own}_{stat}"].astype(float).values
        y = stats.loc[files, f"{other}_{stat}"].astype(float).values
        vx = ((x - x.mean()) ** 2).sum()
        coef = float(((x - x.mean()) * (y - y.mean())).sum() / vx) if vx > 0 else 0.0
        out[key] = max(coef, 0.0)
        info[key] = f"least-squares fit over {len(files)} {src} strains"
    return out["s_rg"], out["s_gr"], info


def trim_outliers(v: np.ndarray, k: float = 8.0) -> np.ndarray:
    """Drop events further than k robust SD (1.4826 x MAD) from the median, e.g. carry-over cells
    from a previous, bright tube that would otherwise inflate the background threshold."""
    v = v[np.isfinite(v)]
    if v.size < 50:
        return v
    med = np.median(v)
    rsd = 1.4826 * np.median(np.abs(v - med))
    if rsd <= 0:
        return v
    return v[np.abs(v - med) <= k * rsd]


def pct_positive(v: np.ndarray, bg_events: np.ndarray, q: float = 99.0) -> tuple[float, float]:
    """% of cells above the q-th percentile of the background distribution."""
    if bg_events is None or len(bg_events) < 50 or len(v) == 0:
        return np.nan, np.nan
    bg_events = trim_outliers(bg_events)
    thr = float(np.percentile(bg_events, q))
    return 100.0 * float((v > thr).mean()), thr


# --------------------------------------------------------------------------------------
# SSC-W window gate (FACSDiva-style "P1" on the SSC-W count histogram)
# --------------------------------------------------------------------------------------
def auto_sscw_window(w: np.ndarray, height_frac: float = 0.25, vmax: float = 262144.0) -> tuple[float, float]:
    """Find the main (single-cell) SSC-W peak and return the window where the smoothed
    histogram stays above `height_frac` x peak height."""
    w = w[np.isfinite(w) & (w > 0) & (w < vmax)]
    if w.size < 50:
        return 0.0, vmax
    h, e = np.histogram(w, bins=512, range=(0, vmax))
    hs = ndimage.gaussian_filter1d(h.astype(float), 2)
    c = (e[:-1] + e[1:]) / 2
    pk = int(np.argmax(hs))
    thr = hs[pk] * height_frac
    lo = pk
    while lo > 0 and hs[lo - 1] >= thr and hs[lo - 1] <= hs[lo]:
        lo -= 1
    hi = pk
    while hi < len(hs) - 1 and hs[hi + 1] >= thr and hs[hi + 1] <= hs[hi]:
        hi += 1
    return float(c[lo]), float(c[hi])


def gate_sscw(df: pd.DataFrame, ssc_w: str, lo: float, hi: float) -> GateResult:
    w = df[ssc_w].values
    m = (w >= lo) & (w <= hi)
    return GateResult(len(df), m.copy(), m, ratio_lo=lo, ratio_hi=hi)
