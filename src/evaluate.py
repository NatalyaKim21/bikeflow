import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.config import TARGET
from sklearn.metrics import make_scorer


def evaluate(y_true, y_pred): # all models are compared with the same metrics (MAE, RMSE, R²). Predictions are clipped at zero because trips cannot be negative
    y_pred = np.clip(y_pred, 0, None)
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred),
    }


def _mae_clipped(y_true, y_pred):
    return mean_absolute_error(y_true, np.clip(y_pred, 0, None))

mae_scorer = make_scorer(_mae_clipped, greater_is_better=False)


def by_group(df, y_pred, group): 
    d = pd.DataFrame({'g': df[group].values, 'y': df[TARGET].values, 'p': y_pred})
    d['abs'] = (d['y'] - d['p']).abs()
    out = d.groupby('g').agg(MAE=('abs', 'mean'), mean_demand=('y', 'mean'))
    out['MAE_pct_of_mean'] = (out['MAE'] / out['mean_demand'] * 100).round(1)
    out.index.name = group
    return out.round(2)


def bias_by_group(df, y_pred, group): 
    d = pd.DataFrame({'g': df[group].values, 'y': df[TARGET].values, 'p': y_pred})
    d['err'] = d['p'] - d['y']
    out = d.groupby('g').agg(bias=('err', 'mean'), mean_demand=('y', 'mean'))
    out['bias_pct_of_mean'] = (out['bias'] / out['mean_demand'] * 100).round(1)
    out.index.name = group
    return out.round(2)