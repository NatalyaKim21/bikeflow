import paths  # noqa: F401
import streamlit as st

from style import apply_style, caption
import numpy as np
import pandas as pd

from src.config import TARGET, FEATURE_SETS
from src.data import load_demand, split_demand
from src.models import make_ridge, make_rf, make_xgb
from src.evaluate import evaluate

st.set_page_config(page_title="Model training", layout="wide")
apply_style()
st.title("Model training")

st.markdown("""
Choose a feature set, an algorithm and its hyperparameters, then train the model.
It is fitted on the training period and scored on the validation period, which is
how the final model was selected. The test set is not used here.
""")


@st.cache_data
def get_splits():
    return split_demand(load_demand())


train, val, test = get_splits()

c1, c2 = st.columns(2)
fset = c1.selectbox("Feature set", list(FEATURE_SETS.keys()), index=2)
algo = c2.selectbox("Algorithm", ["Ridge", "Random forest", "XGBoost"])

cols = FEATURE_SETS[fset]

if algo == "Ridge":
    alpha = st.selectbox("alpha (regularisation strength)",
                         [0.01, 0.1, 1, 10, 100, 1000], index=4)
    model = make_ridge(cols, alpha)

elif algo == "Random forest":
    a, b, c = st.columns(3)
    depth = a.selectbox("max_depth", [8, 12, 20, None], index=2)
    leaf = b.selectbox("min_samples_leaf", [2, 5, 20, 50], index=0)
    feats = c.selectbox("max_features", [0.3, 0.5, 1.0], index=0)
    model = make_rf(cols, depth, leaf).set_params(model__max_features=feats)

else:
    a, b, c, d = st.columns(4)
    lr = a.selectbox("learning_rate", [0.005, 0.01, 0.1], index=1)
    depth = b.selectbox("max_depth", [3, 5, 7], index=1)
    trees = c.selectbox("n_estimators", [200, 600, 1000], index=0)
    lam = d.selectbox("reg_lambda", [1, 10], index=0)
    model = (make_xgb(cols, lr, depth)
             .set_params(model__n_estimators=trees, model__reg_lambda=lam))
    caption("The final XGBoost used 1000 trees. The default here is 200 so that "
            "the page stays responsive on the free hosting tier.")

if st.button("Train model", type="primary"):
    with st.spinner("Training..."):
        model.fit(train[["city"] + cols], train[TARGET])
        pred = model.predict(val[["city"] + cols])
        res = evaluate(val[TARGET], pred)
        base = evaluate(val[TARGET], val["lag_168"])

    st.subheader("Validation results")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", round(res["MAE"], 2),
              delta=round(res["MAE"] - base["MAE"], 2), delta_color="inverse")
    m2.metric("RMSE", round(res["RMSE"], 2),
              delta=round(res["RMSE"] - base["RMSE"], 2), delta_color="inverse")
    m3.metric("R²", round(res["R2"], 3),
              delta=round(res["R2"] - base["R2"], 3))

    caption(f"Change shown against the naive baseline (same hour last week): "
               f"MAE {base['MAE']:.2f}, RMSE {base['RMSE']:.2f}, R² {base['R2']:.2f}. "
               f"Mean demand on the validation set is {val[TARGET].mean():.1f} trips per hour.")

    chart = pd.DataFrame({"Actual": val[TARGET].values[:168],
                          "Predicted": np.clip(pred, 0, None)[:168]})
    st.subheader("First week of the validation period")
    st.line_chart(chart, color=["#9575CD", "#D4537E"])

with st.expander("Hyperparameters of the final models"):
    st.dataframe(pd.DataFrame([
        {"model": "Ridge", "features": "time+lags", "val MAE": 6.53, "final": "",
         "hyperparameters": "alpha = 100"},
        {"model": "Random forest", "features": "time+lags+weather", "val MAE": 6.06,
         "final": "✓ selected",
         "hyperparameters": "max_depth = 20, min_samples_leaf = 2, max_features = 0.3"},
        {"model": "XGBoost", "features": "time+lags+weather", "val MAE": 6.07, "final": "",
         "hyperparameters": "learning_rate = 0.01, max_depth = 5, n_estimators = 1000, reg_lambda = 1"},
    ]), use_container_width=True, hide_index=True)
    caption("The random forest is the final model: it has the lowest validation MAE "
               "(6.06, against 6.07 for XGBoost). Selected by lowest validation MAE in a grid search. Fixed in all "
               "models: random_state = 42; random forest n_estimators = 200; "
               "XGBoost subsample = 0.8, colsample_bytree = 0.8.")