from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

def make_ridge(num_cols, alpha):
    prep = ColumnTransformer([
        ('city', OneHotEncoder(handle_unknown='ignore'), ['city']),
        ('num', StandardScaler(), num_cols),
    ])
    return Pipeline([('prep', prep), ('model', Ridge(alpha=alpha))])


def make_rf(num_cols, max_depth, min_leaf):
    prep = ColumnTransformer([
        ('city', OneHotEncoder(handle_unknown='ignore'), ['city']),
        ('num', 'passthrough', num_cols),
    ])
    rf = RandomForestRegressor(n_estimators=200, max_depth=max_depth,
                               min_samples_leaf=min_leaf, n_jobs=-1, random_state=42)
    return Pipeline([('prep', prep), ('model', rf)])


def make_xgb(num_cols, lr, depth):
    prep = ColumnTransformer([
        ('city', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['city']),
        ('num', 'passthrough', num_cols),
    ])
    xgb = XGBRegressor(n_estimators=300, learning_rate=lr, max_depth=depth,
                       subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                       n_jobs=-1, random_state=42)
    return Pipeline([('prep', prep), ('model', xgb)])