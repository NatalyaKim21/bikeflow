import paths  # noqa: F401
import streamlit as st
import numpy as np
import pandas as pd

from src.config import TARGET, FEATURE_SETS
from src.data import load_demand, split_demand
from src.models import make_ridge, make_rf, make_xgb
from src.evaluate import evaluate, by_group, bias_by_group

st.set_page_config(page_title="Forecast and evaluation", layout="wide")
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

    preds, rows = {}, [{"model": "Baseline (last week)", "features": "—",
                        **evaluate(test[TARGET], test["lag_168"])}]
    for name, (builder, fset) in FINAL.items():
        cols = FEATURE_SETS[fset]
        m = builder(cols).fit(trval[["city"] + cols], trval[TARGET])
        p = np.clip(m.predict(test[["city"] + cols]), 0, None)
        preds[name] = p
        rows.append({"model": name, "features": fset, **evaluate(test[TARGET], p)})
    return test.reset_index(drop=True), preds, pd.DataFrame(rows).round(2)


test, preds, results = fit_final()

st.subheader("Test set results")
st.dataframe(results, use_container_width=True, hide_index=True)
st.caption(f"Mean demand on the test set is {test[TARGET].mean():.1f} trips per hour. "
           "All three models improve on the baseline, and the differences between "
           "them are small, so the ranking depends on the metric.")

st.divider()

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
st.caption("The models follow the daily and weekly rhythm but tend to miss sharp "
           "peaks: tree-based models predict an average of similar past hours, and "
           "one-off events (weather shocks, local events) are not in the features.")

st.divider()
st.subheader("Where the model makes mistakes")

t1, t2, t3 = st.tabs(["By city", "By hour", "By rain"])
with t1:
    st.dataframe(by_group(test, p, "city"), use_container_width=True)
    st.caption("MAE as a percentage of mean demand makes cities of different size "
               "comparable.")
with t2:
    st.dataframe(by_group(test, p, "hour"), use_container_width=True)
    st.caption("Absolute errors are largest in the afternoon peak, when demand is "
               "highest. In relative terms the night hours look worst, but there "
               "the mean demand is only one to two trips, so the percentage is "
               "misleading.")
with t3:
    st.dataframe(by_group(test, p, "is_rain"), use_container_width=True)
    st.caption("0 = dry hours, 1 = hours with precipitation. Errors are larger when "
            "it rains, even though rain is one of the features.")

st.subheader("Bias by city")
st.dataframe(bias_by_group(test, p, "city"), use_container_width=True)
st.caption("Positive values mean the model overestimates demand, negative that it "
           "underestimates it. The models tend to overestimate in cities where "
           "demand fell between the training and test periods, and underestimate "
           "where it rose, because they rely on recent history.")