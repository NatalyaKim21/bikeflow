import paths  # noqa: F401
import streamlit as st

st.set_page_config(page_title="BikeFlow", page_icon="🚲", layout="wide")

st.title("BikeFlow — hourly bike-sharing demand forecasting")

st.markdown("""
### Business case
A bike-sharing operator needs to know how many trips to expect in each city and
each hour, in order to decide how many bikes to deploy and when to rebalance
stations.

### Data
- **Trips:** 393,182 trips in eight European cities, August 2024 – May 2025
  ([Zenodo, CC BY 4.0](https://zenodo.org/records/22042609))
- **Weather:** hourly temperature, precipitation, wind and humidity from
  [Open-Meteo](https://open-meteo.com) (CC BY 4.0, ERA5 reanalysis)

### What this app shows
Use the pages in the sidebar to explore the data, see the preprocessing steps,
train models and inspect their errors.
""")