import paths  # noqa: F401
import streamlit as st

from style import apply_style, caption
import pandas as pd

from src.data import load_demand

st.set_page_config(page_title="Data explorer", layout="wide")
apply_style()
st.title("Data explorer")


@st.cache_data
def get_data():
    return load_demand()


df = get_data()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", len(df))
c2.metric("Columns", df.shape[1])
c3.metric("Cities", df["city"].nunique())
caption(f"Period: {df['date'].min():%d %b %Y} – {df['date'].max():%d %b %Y}")

options = ["All cities"] + sorted(df["city"].unique().tolist())
city = st.selectbox("City", options)
d = df if city == "All cities" else df[df["city"] == city]

col1, col2, col3 = st.columns(3)
col1.metric("Hours in data", len(d))
col2.metric("Mean trips per hour", round(d["trips"].mean(), 1))
col3.metric("Max trips in an hour", int(d["trips"].max()))

st.subheader("Descriptive statistics")
st.dataframe(
    d[["trips", "temperature_2m", "precipitation", "wind_speed_10m"]].describe().T.round(2),
    use_container_width=True,
)
caption("Statistics of the raw trip records (duration, distance, speed) are in "
           "the EDA notebook; this page describes the aggregated modelling table.")

st.subheader("Average demand by hour of day")
st.bar_chart(d.groupby("hour")["trips"].mean(), color="#9575CD")

st.subheader("Weekday vs weekend profile")
profile = d.pivot_table(index="hour", columns="is_weekend", values="trips", aggfunc="mean")
profile.columns = ["Weekday", "Weekend"]
st.line_chart(profile, color=["#9575CD", "#D4537E"])

st.subheader("Average trips per day by weekday")
names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
daily = d.groupby(["date", "weekday"])["trips"].sum().reset_index()
by_wd = daily.groupby("weekday")["trips"].mean()
by_wd.index = [names[i] for i in by_wd.index]
st.bar_chart(by_wd, color="#9575CD")

st.subheader("Daily demand over the period")
if city == "All cities":
    st.info("Select a city to see daily demand. Cities were observed in different "
            "periods, so a combined line would mix different cities and gaps.")
else:
    st.line_chart(d.groupby("date")["trips"].sum(), color="#9575CD")

st.subheader("Hourly profile by city (share of city trips)")
caption("This chart always compares all cities, regardless of the selection above.")
hourly = df.pivot_table(index="hour", columns="city", values="trips", aggfunc="mean")
st.line_chart(hourly / hourly.sum())

with st.expander("Show raw data"):
    st.dataframe(d.head(200), use_container_width=True)