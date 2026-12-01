import paths  # noqa: F401
import streamlit as st

from style import apply_style, caption
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FEATURE_SETS
from src.data import load_demand

st.set_page_config(page_title="Preprocessing", layout="wide")
apply_style()
st.title("Preprocessing")

@st.cache_data
def get_data():
    return load_demand()

df = get_data()

st.markdown("""
Raw data: 393,182 individual trips. The target is the number of trips per city
and hour, so the trips were aggregated and turned into a feature table.
""")

st.subheader("Steps")

st.markdown("##### 1. Aggregation")
st.markdown("""
Trips were counted per city, date and hour, so that one row represents one
city-hour and the count becomes the target.
""")

st.markdown("##### 2. Missing values")
st.markdown("""
Hours in which nobody rode are absent from the raw data rather than recorded as
zero. A complete city × date × hour grid was therefore built and the empty hours
filled with zero demand. Without this step the hourly sequence would have gaps and
the lag features below would point at the wrong hours.
""")

st.markdown("##### 3. Correcting error data")
st.markdown("""
On 20 September 2024 all five Czech cities record zero trips between 09:00 and
13:00, which is unlikely to be real demand and matches the data collection gaps
mentioned in the dataset documentation. These rows, and the rows whose lag
features are computed from them, are flagged and excluded from training and
evaluation, but kept in the table so that the hourly sequence stays intact.
""")

st.markdown("##### 4. Feature engineering")
st.markdown("""
- **Calendar:** hour as sine and cosine, so that 23:00 and 00:00 are close to each
  other, plus weekday, weekend and public holiday indicators.
- **Lags:** demand 24 and 168 hours earlier and a 24-hour rolling mean. All of them
  use data at least 24 hours old, so the forecast is made a day ahead.
- **Weather:** hourly temperature, precipitation, wind and humidity from Open-Meteo,
  joined by city, date and hour, plus a binary rain indicator.
""")

st.markdown("##### 5. Scaling and encoding")
st.markdown("""
The city is one-hot encoded and the numeric features are standardised inside the
model pipeline, which is fitted on the training rows only, so that no information
from the validation or test periods leaks into the transformation. Scaling matters
for Ridge, which compares coefficients across features; the tree-based models do
not need it and use the raw values.
""")

st.markdown("##### 6. Time-based split")
st.markdown("""
Inside each city the first 70% of days are used for training, the next 15% for
validation and the last 15% for testing. A random split would place neighbouring
hours on both sides of the boundary and leak information from the test period.
""")

st.subheader("Data processing history")
history = pd.DataFrame([
    {"Step": "1. Raw trips", "Rows": 393182,
     "What changed": "one row per individual trip"},
    {"Step": "2. Aggregated to city-date-hour", "Rows": 15079,
     "What changed": "trips counted per hour; the count becomes the target"},
    {"Step": "3. Complete grid with zero fill", "Rows": 16128,
     "What changed": "hours with no trips added as zero demand"},
    {"Step": "4. Lag features added", "Rows": 14784,
     "What changed": "first week of each city dropped (no 168-hour lag available)"},
    {"Step": "5. Data gap excluded", "Rows": 14594,
     "What changed": "190 flagged rows kept in the table but not used for modelling"},
])
st.dataframe(history, use_container_width=True, hide_index=True)
caption("Each step is reproduced in notebooks 02_preparation and 03_weather.")

st.subheader("Resulting table")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", len(df))
c2.metric("Zero-demand hours", int((df["trips"] == 0).sum()))
c3.metric("Rows excluded", int(df["exclude"].sum()))
caption("Counts are for the modelling table, after the first week of each city "
           "was removed by the lag features.")

st.subheader("Split sizes per city")
counts = df[df["exclude"] == 0].pivot_table(
    index="city", columns="split", values="trips", aggfunc="size"
)[["train", "val", "test"]]
st.dataframe(counts, use_container_width=True)

st.subheader("Feature groups")
group = st.radio("Feature set", list(FEATURE_SETS.keys()), horizontal=True)
st.write(f"**{len(FEATURE_SETS[group])} features:** " + ", ".join(FEATURE_SETS[group]))
caption("Models are compared on these three sets to measure what each group of "
           "features contributes.")

st.subheader("Correlation matrix (training set)")
cols = ["trips", "hour_sin", "hour_cos", "weekday", "is_weekend", "is_holiday",
        "lag_24", "lag_168", "roll_24"]
train_rows = df[(df["split"] == "train") & (df["exclude"] == 0)]
corr = train_rows[cols].corr()

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, ax=ax,
            cmap=sns.diverging_palette(290, 350, s=70, l=60, as_cmap=True))
st.pyplot(fig)

caption("Computed on the training set only, so that validation and test data "
           "do not influence feature decisions. Lag features are the most strongly "
           "correlated with demand; the correlation with hour understates its "
           "importance because the daily pattern is non-linear.")

with st.expander("Show the feature table"):
    st.dataframe(df.head(200), use_container_width=True)