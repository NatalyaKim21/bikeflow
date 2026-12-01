import paths  # noqa: F401
import streamlit as st

from style import apply_style, caption, note
import numpy as np
import pandas as pd

from src.config import TARGET, FEATURE_SETS
from src.data import load_demand, split_demand
from src.models import make_ridge, make_rf, make_xgb
from src.evaluate import evaluate, by_group, bias_by_group

st.set_page_config(page_title="Forecast and evaluation", layout="wide")
apply_style()
st.title("Forecast and evaluation")

st.markdown("""
The models below use the hyperparameters selected on the validation set. Each one
is refitted on the training and validation periods and evaluated once on the test
period, together with a naive baseline that repeats demand from the same hour a
week earlier.
""")

FINAL = {
    "Ridge": (lambda c: make_ridge(c, 100), "time+lags"),
    "Random forest": (lambda c: make_rf(c, 20, 2).set_params(model__max_features=0.3),
                      "time+lags+weather"),
    "XGBoost": (lambda c: make_xgb(c, 0.01, 5).set_params(model__n_estimators=1000,
                                                          model__reg_lambda=1),
                "time+lags+weather"),
}


@st.cache_resource(show_spinner="Training the final models...")
def fit_final():
    df = load_demand()
    train, val, test = split_demand(df)
    trval = pd.concat([train, val])

    preds, rows, models = {}, [{"model": "Baseline (last week)", "features": "—",
                                **evaluate(test[TARGET], test["lag_168"])}], {}
    for name, (builder, fset) in FINAL.items():
        cols = FEATURE_SETS[fset]
        m = builder(cols).fit(trval[["city"] + cols], trval[TARGET])
        p = np.clip(m.predict(test[["city"] + cols]), 0, None)
        preds[name] = p
        models[name] = (m, cols)
        rows.append({"model": name, "features": fset, **evaluate(test[TARGET], p)})
    return test.reset_index(drop=True), preds, pd.DataFrame(rows).round(2), models


test, preds, results, models = fit_final()

st.subheader("Test set results")
st.dataframe(results, use_container_width=True, hide_index=True)
caption(f"Mean demand on the test set is {test[TARGET].mean():.1f} trips per hour. "
           "All three models improve on the baseline, and the differences between "
           "them are small, so the ranking depends on the metric. The random forest "
           "was selected as the final model on the lowest validation MAE.")

tab_errors, tab_predict = st.tabs(["📉 Forecasts and errors", "🔮 Interactive prediction"])

with tab_errors:
    c1, c2 = st.columns(2)
    model_name = c1.selectbox("Model", list(FINAL.keys()), index=1)
    city = c2.selectbox("City", sorted(test["city"].unique()))

    p = preds[model_name]
    mask = (test["city"] == city).values
    days = st.slider("Days to show", 3, 21, 7)

    chart = pd.DataFrame({"Actual": test.loc[mask, TARGET].values[:days * 24],
                          "Forecast": p[mask][:days * 24]})
    st.subheader(f"Actual vs forecast — {city}")
    st.line_chart(chart, color=["#9575CD", "#D4537E"])
    caption("The models follow the daily and weekly rhythm but tend to miss sharp "
               "peaks: tree-based models predict an average of similar past hours, and "
               "one-off events (weather shocks, local events) are not in the features.")

    st.divider()
    st.subheader("Where the model makes mistakes")

    t1, t2, t3 = st.tabs(["🏙️ By city", "🕐 By hour", "🌧️ By rain"])
    with t1:
        st.dataframe(by_group(test, p, "city"), use_container_width=True)
        caption("MAE as a percentage of mean demand makes cities of different size "
                   "comparable.")
    with t2:
        st.dataframe(by_group(test, p, "hour"), use_container_width=True)
        caption("Absolute errors are largest in the afternoon peak, when demand is "
                   "highest. In relative terms the night hours look worst, but there "
                   "the mean demand is only one to two trips, so the percentage is "
                   "misleading.")
    with t3:
        st.dataframe(by_group(test, p, "is_rain"), use_container_width=True)
        caption("0 = dry hours, 1 = hours with precipitation. Errors are larger when "
                   "it rains, even though rain is one of the features.")

    st.subheader("Bias by city")
    st.dataframe(bias_by_group(test, p, "city"), use_container_width=True)
    caption("Positive values mean the model overestimates demand, negative that it "
               "underestimates it. The bias varies widely between cities and shows no "
               "consistent relationship with the change in demand level between the "
               "training and test periods; the cause was not established.")

with tab_predict:
    note("Enter the conditions for a single hour and the selected model will "
         "predict how many trips to expect. In operational use the three "
         "<b>recent demand</b> values would be read automatically from the "
         "operator's own records; they are entered by hand here so that scenarios "
         "can be explored, for example what happens to demand when it rains.")

    c1, c2, c3 = st.columns(3)
    in_city = c1.selectbox("City", sorted(test["city"].unique()), key="wi_city")
    in_hour = c2.slider("Hour of day", 0, 23, 17)
    in_model = c3.selectbox("Model", list(models.keys()), index=1, key="wi_model")

    c1, c2 = st.columns(2)
    in_weekend = c1.checkbox("Weekend")
    in_holiday = c2.checkbox("Public holiday")

    st.markdown("**Recent demand**")
    c1, c2, c3 = st.columns(3)
    in_lag24 = c1.number_input("Trips in the same hour yesterday", 0, 300, 40)
    in_lag168 = c2.number_input("Trips in the same hour last week", 0, 300, 40)
    in_roll = c3.number_input("Average trips per hour over the last day",
                              0.0, 300.0, 20.0)

    st.markdown("**Weather**")
    c1, c2, c3, c4 = st.columns(4)
    in_temp = c1.slider("Temperature, °C", -10.0, 40.0, 15.0)
    in_prec = c2.slider("Precipitation, mm", 0.0, 16.0, 0.0)
    in_wind = c3.slider("Wind speed, km/h", 0.0, 50.0, 10.0)
    in_hum = c4.slider("Humidity, %", 0, 100, 70)

    # One row in exactly the format the pipeline was fitted on. The hour is encoded
    # as sine and cosine, and is_rain is derived from precipitation, in the same way
    # as in the preparation notebook.
    row = pd.DataFrame([{
        "city": in_city,
        "hour_sin": np.sin(2 * np.pi * in_hour / 24),
        "hour_cos": np.cos(2 * np.pi * in_hour / 24),
        "is_weekend": int(in_weekend),
        "is_holiday": int(in_holiday),
        "lag_24": in_lag24,
        "lag_168": in_lag168,
        "roll_24": in_roll,
        "temperature_2m": in_temp,
        "precipitation": in_prec,
        "wind_speed_10m": in_wind,
        "relative_humidity_2m": in_hum,
        "is_rain": int(in_prec > 0),
    }])

    model, cols = models[in_model]
    prediction = float(np.clip(model.predict(row[["city"] + cols])[0], 0, None))
    st.metric("Predicted trips in that hour", round(prediction, 1))
