import paths  # noqa: F401
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FEATURE_SETS
from src.data import load_demand

st.set_page_config(page_title="Preprocessing", layout="wide")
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
st.markdown("""
1. **Aggregation** — one row per city, date and hour; the target is the trip count.
2. **Complete grid** — hours without trips are missing from the raw data, so a full
   city × date × hour grid was built and empty hours filled with zero.
3. **Calendar features** — hour as sine and cosine (so 23:00 and 00:00 are close),
   weekday, weekend and public holiday indicators.
4. **Lag features** — demand 24 and 168 hours earlier, plus a 24-hour rolling mean.
   All of them use data at least 24 hours old, so the forecast is made a day ahead.
5. **Weather** — hourly temperature, precipitation, wind and humidity joined by
   city, date and hour.
6. **Chronological split** — inside each city: first 70% of days for training,
   next 15% for validation, last 15% for testing. A random split would leak
   information between neighbouring hours.
7. **Data gap flag** — on 20 September 2024 all five Czech cities record zero trips
   between 09:00 and 13:00. These rows and the rows whose lag features use them are
   excluded from training and evaluation, but kept so the hourly sequence stays intact.
""")

st.subheader("Resulting table")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", len(df))
c2.metric("Zero-demand hours", int((df["trips"] == 0).sum()))
c3.metric("Rows excluded", int(df["exclude"].sum()))
st.caption("Counts are for the modelling table, after the first week of each city "
           "was removed by the lag features.")

st.subheader("Split sizes per city")
counts = df[df["exclude"] == 0].pivot_table(
    index="city", columns="split", values="trips", aggfunc="size"
)[["train", "val", "test"]]
st.dataframe(counts, use_container_width=True)

st.subheader("Feature groups")
group = st.radio("Feature set", list(FEATURE_SETS.keys()), horizontal=True)
st.write(f"**{len(FEATURE_SETS[group])} features:** " + ", ".join(FEATURE_SETS[group]))
st.caption("Models are compared on these three sets to measure what each group of "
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

st.caption("Computed on the training set only, so that validation and test data "
           "do not influence feature decisions. Lag features are the most strongly "
           "correlated with demand; the correlation with hour understates its "
           "importance because the daily pattern is non-linear.")

with st.expander("Show the feature table"):
    st.dataframe(df.head(200), use_container_width=True)