# Yeast Reporter FACS Analyser

A Python (Streamlit) web app that analyses FACS Canto `.fcs` files for the synthetic promoter/terminator reporter project.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Upload `.fcs` files in the sidebar, or tick **Use bundled example data**.

To make it a public website, push this folder to GitHub and deploy it on Streamlit Community Cloud (share.streamlit.io). Choose `app.py` as the entry point.

## Workflow (matches the Day 3 protocol)

1. **Samples:** assign roles (Background = BY4741 / YDK901, Reference = ladder strains, Sample, Exclude) and set replicate groups.
2. **Gating:** by default, a P1 window on the SSC-W count histogram (FACSDiva-style; single cells form the first SSC-W peak). The window is either shared by all samples (default 61,000–73,000) or auto-detected per sample. The alternative strategy gates FSC-A/SSC-A plus FSC-H/FSC-A singlets.
3. **Fluorescence:** overlaid single-cell histograms for green (`488-B-A`, 530/30) and red (`561-C-A`, 610/20), plus a green-vs-red plot to check spill-over.
4. **Results:** background-subtracted median (or mean or geometric mean), intensity relative to a chosen reference strain, optional calibration against known ladder intensities, and noise metrics (CV, robust CV, autofluorescence-corrected CV). Replicate means ± SD are shown with plots, and results export to CSV.
5. **Report (FACSDiva-style):** one page per tube with FSC-A vs SSC-A (P1 in red), the SSC-W histogram with the P1 gate, green and red histograms of P1, red vs green, and the population/statistics tables. Downloads as PNG or PDF per sample, or as one multi-page PDF for all samples.

## Files

- `app.py`: the web interface
- `report.py`: FACSDiva-style report pages (matplotlib)
- `facs_core.py`: FCS parser, gating and statistics (numpy/scipy only, can be used from scripts or notebooks)
- `example_data/`: the 9 Dec 2026 session files (constructs, mNG/mSc ladder, BY4741, YDK901-1)

## Using the core module in a script

```python
from facs_core import read_fcs, gate, GateParams, sample_summary
f = read_fcs("example_data/Samples_G1_PGK1-mNG_044.fcs")
g = gate(f.data, GateParams())
print(sample_summary(f, g, "488-B-A", "561-C-A", "FSC-A", size_normalise=False))
```
