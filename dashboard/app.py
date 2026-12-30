"""Read-only research workbench scaffold."""
import streamlit as st

st.set_page_config(page_title="Structural Resilience Spectrography", layout="wide")
st.title("Structural Resilience Spectrography")
st.caption("Research workbench · read-only · experimental")
st.warning("Bootstrap only: no validated composite score or production actuation.")
st.markdown("""
### Experiment comparison
The initial workbench separates three model families:
- **SRI-only** — structural resilience features under a declared graph/operator model.
- **Spectral-only** — time-frequency and modal features with declared cadence and preprocessing.
- **Combined** — aligned feature sets evaluated on identical splits.

Upload and validate experiment outputs in a later phase. No data is sent anywhere.
""")
st.info("Next: implement schema-validated CSV ingestion, provenance display, matched splits, and control-result reporting.")
