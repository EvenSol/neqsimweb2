"""Redirect existing Autoclave Simulator bookmarks, including on the first request after startup."""

import streamlit as st

st.switch_page(
    "pages/100_CO2_autoclaveSimulator.py",
    query_params={key: st.query_params.get_all(key) for key in st.query_params},
)
