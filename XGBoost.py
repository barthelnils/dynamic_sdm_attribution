"""Gradient-boosted trees with fold-specific weighting of the response classes."""
import numpy as np

from settings import SELECTED


def fit(train, predictors, seed=42, eval_metric="auc", settings=None):
    from xgboost import XGBClassifier

    settings = SELECTED["XGBoost"] if settings is None else settings
    X = train[predictors].to_numpy(dtype=np.float32)
    y = train.presence.to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Training data must contain presences and background.")
    model = XGBClassifier(
        objective="binary:logistic", eval_metric=eval_metric, tree_method="hist",
        random_state=seed, n_jobs=8, scale_pos_weight=float((y == 0).sum() / (y == 1).sum()),
        **settings,
    )
    model.fit(X, y)
    return model


def predict(model, data, predictors):
    return model.predict_proba(data[predictors].to_numpy(dtype=np.float32))[:, 1]
