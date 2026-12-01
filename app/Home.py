import paths  # noqa: F401
import streamlit as st

from style import apply_style, caption

from src.data import load_demand

st.set_page_config(page_title="BikeFlow", page_icon="🚲", layout="wide")
apply_style()

# Simple hand-drawn bicycle, kept inline so the app needs no image files.
BIKE = """
<svg width="120" height="70" viewBox="0 0 170 100" fill="none"
     xmlns="http://www.w3.org/2000/svg" role="img" aria-label="bicycle">
  <circle cx="35" cy="70" r="24" stroke="#D4537E" stroke-width="4"/>
  <circle cx="135" cy="70" r="24" stroke="#D4537E" stroke-width="4"/>
  <path d="M35 70 L75 70 L95 32 L115 70 M75 70 L95 32 M95 32 L135 70"
        stroke="#9575CD" stroke-width="4" stroke-linecap="round"
        stroke-linejoin="round"/>
  <path d="M70 34 L86 34" stroke="#9575CD" stroke-width="4" stroke-linecap="round"/>
  <path d="M113 30 L122 30" stroke="#9575CD" stroke-width="4" stroke-linecap="round"/>
  <path d="M115 70 L115 30" stroke="#9575CD" stroke-width="4" stroke-linecap="round"/>
  <circle cx="78" cy="70" r="6" stroke="#D4537E" stroke-width="3"/>
</svg>
"""

left, right = st.columns([3, 1])
left.title("BikeFlow — hourly bike-sharing demand forecasting")
right.markdown(BIKE, unsafe_allow_html=True)


@st.cache_data
def get_data():
    return load_demand()


df = get_data()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Trips analysed", "393,182")
c2.metric("Cities", int(df["city"].nunique()))
c3.metric("Hours modelled", f"{len(df):,}")
c4.metric("Best model MAE", "5.87", delta="-1.21 vs baseline",
          delta_color="inverse")
caption(f"Period covered: {df['date'].min():%d %b %Y} – {df['date'].max():%d %b %Y}. "
           "MAE is the mean absolute error in trips per hour on the held-out test set.")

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

### What you can do on each page
- **Data explorer** — pick a city and see how demand varies by hour, by day of the
  week and over the collection period, together with summary statistics.
- **Preprocessing** — follow the data from 393,182 individual trips to the
  modelling table, see the split sizes, the feature groups and the correlations.
- **Model training** — choose a feature set, an algorithm and its hyperparameters,
  train the model yourself and compare it with the naive baseline on the
  validation period.
- **Forecast and evaluation** — see how the three final models score on the
  held-out test period, where their errors are largest, and predict demand for
  conditions you enter yourself.
""")

st.subheader("Average demand by hour of day")
st.bar_chart(df.groupby("hour")["trips"].mean(), color="#9575CD")
caption("Averaged over all eight cities. Demand is lowest at night and peaks in "
           "the late afternoon.")
