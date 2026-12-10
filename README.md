# Yeast Reporter FACS Analyser

A website that analyses FACS Canto `.fcs` files.

Available at: https://facs-analyser.streamlit.app



## Workflow

1. **Samples:** assign roles (Background = BY4741 / YDK901, Reference = ladder strains, Sample, Exclude) and set replicate groups.
2. **Gating:** by default, a P1 window on the SSC-W count histogram (FACSDiva-style; single cells form the first SSC-W peak). The window is either shared by all samples (default 61,000–73,000) or auto-detected per sample. The alternative strategy gates FSC-A/SSC-A plus FSC-H/FSC-A singlets.
3. **Fluorescence:** overlaid single-cell histograms for green (`488-B-A`, 530/30) and red (`561-C-A`, 610/20), plus a green-vs-red plot to check spill-over.
4. **Results:** background-subtracted median (or mean or geometric mean), intensity relative to a chosen reference strain, optional calibration against known ladder intensities, and noise metrics (CV, robust CV, autofluorescence-corrected CV). Replicate means ± SD are shown with plots, and results export to CSV.
5. **Report (FACSDiva-style):** one page per tube with FSC-A vs SSC-A (P1 in red), the SSC-W histogram with the P1 gate, green and red histograms of P1, red vs green, and the population/statistics tables. Downloads as PNG or PDF per sample, or as one multi-page PDF for all samples.
