"""Spatial validation, ensemble predictions and temporal model comparison."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from settings import SEED

SPECIES = (
    "Coronella austriaca", "Epidalea calamita", "Hyla arborea",
    "Lacerta agilis", "Pelobates fuscus", "Rana arvalis", "Triturus cristatus",
)
YEARS = tuple(range(2007, 2025))
FOLDS = (1, 2, 3, 4, 5)
MODELS = ("ANN", "MaxEnt", "XGBoost")
CELL = ["row", "col"]
CELL_YEAR = ["year", *CELL]
PERIODS = ((2007, 2012), (2013, 2018), (2019, 2024))

def check_folds(*tables):
    """Verify that all records in a raster cell share one spatial fold."""
    folds = pd.concat([t[CELL + ["fold"]] for t in tables], ignore_index=True)
    if not folds.fold.isin(FOLDS).all() or folds.groupby(CELL).fold.nunique().gt(1).any():
        raise ValueError("Assign each raster cell to exactly one spatial fold before fitting.")

def sample_background(presences, target_group, predictors, fold, training,
                      static=False, seed_offset=0):
    """Sample up to ten target-group background records per presence for a spatial split."""
    def side(table):
        return table.loc[(table.fold != fold) if training else (table.fold == fold)]

    presences, target_group = side(presences), side(target_group)
    tables = []
    for year in ([None] if static else YEARS):
        p = presences if static else presences[presences.year == year]
        b = target_group if static else target_group[target_group.year == year]
        keys = CELL_YEAR if static and "year" in p.columns else CELL
        p = p.sort_values(keys).drop_duplicates(CELL)
        keys = CELL_YEAR if static and "year" in b.columns else CELL
        b = b.sort_values(keys).drop_duplicates(CELL)
        if static:
            p = p.dropna(subset=predictors)
        occupied = pd.MultiIndex.from_frame(p[CELL])
        b = b.loc[~pd.MultiIndex.from_frame(b[CELL]).isin(occupied)]
        if p.empty or b.empty:
            continue
        if static:
            seed = SEED + fold + (0 if training else 1000)
        else:
            seed = SEED + year + 1000 * fold + (0 if training else 500000) + seed_offset
        n = min(len(b), 10 * len(p), 150000 if not static else len(b))
        b = b.sample(n=n, random_state=seed)
        tables.extend([p.assign(presence=1), b.assign(presence=0)])
    if not tables:
        return pd.DataFrame(columns=[*presences.columns, "presence"])
    return pd.concat(tables, ignore_index=True).dropna(subset=predictors)

def fit_model(model, train, predictors, fold, jar=None,
              comparison=False, static=False, species="species", settings=None, seed=None):
    """Fit a selected configuration and return its predictor and epoch count."""
    if train.fold.eq(fold).any():
        raise ValueError("Outer fold found in fitting data.")
    if model == "ANN":
        import ANN
        if seed is None:
            seed = 42 + (20000 if static else 10000) + fold if comparison else 42 + fold
        fitted, epochs = ANN.fit(train, predictors, seed=seed, settings=settings)
        return lambda data: ANN.predict(fitted, data, predictors), epochs
    if model == "XGBoost":
        import XGBoost
        if seed is None:
            seed = (42 + (20000 if static else 10000) + fold if comparison
                    else 42 + 10 + 1000 * fold)
        fitted = XGBoost.fit(train, predictors, seed, "logloss" if comparison else "auc", settings=settings)
        return lambda data: XGBoost.predict(fitted, data, predictors), None
    if model == "MaxEnt":
        import MaxEnt
        mode = "index" if comparison else "spatial"
        fitted = MaxEnt.fit(train, predictors, jar, species=species, coordinate_mode=mode,
                            settings=settings, comparison=comparison)
        return lambda data: MaxEnt.predict(fitted, data, predictors, jar), None
    raise ValueError(f"Unknown model: {model}")


def spatial_cv(model, presences, target_group, predictors, jar=None, species="species", settings=None):
    """Five-fold spatial CV and final fitting rows for one species."""
    check_folds(presences, target_group)
    predictions, final_rows, epochs = [], [], []
    for fold in FOLDS:
        train = sample_background(presences, target_group, predictors, fold, True)
        val = sample_background(presences, target_group, predictors, fold, False)
        if train.presence.nunique() != 2 or val.presence.nunique() != 2:
            continue
        predict, n_epochs = fit_model(model, train, predictors, fold, jar, species=species, settings=settings)
        predictions.append(val[CELL_YEAR + ["presence"]].assign(
            fold=fold, score=predict(val)))
        if n_epochs is not None:
            epochs.append(n_epochs)
        final_rows.extend([train, val])
    if not predictions:
        raise ValueError("No evaluable spatial folds.")
    data = pd.concat(final_rows, ignore_index=True).drop_duplicates(CELL_YEAR + ["presence"])
    return pd.concat(predictions, ignore_index=True), data, epochs


def fit_final(model, data, predictors, epochs=(), jar=None, species="species", directory=None, settings=None):
    """Fit the pooled spatial-validation records and optionally save the fitted model."""
    if model == "ANN":
        import ANN
        fitted = ANN.fit_final(data, predictors, epochs, settings=settings)
        if directory is not None:
            import joblib
            net, imputer, scaler = fitted
            net.save(directory / "ann.keras")
            joblib.dump((imputer, scaler), directory / "ann_preprocessing.joblib")
        return lambda frame: ANN.predict(fitted, frame, predictors)
    if model == "XGBoost":
        import XGBoost
        fitted = XGBoost.fit(data, predictors, settings=settings)
        if directory is not None:
            fitted.save_model(str(directory / "xgboost.json"))
        return lambda frame: XGBoost.predict(fitted, frame, predictors)
    if model == "MaxEnt":
        import MaxEnt
        fitted = MaxEnt.fit(data, predictors, jar, species, settings=settings)
        if directory is not None:
            (directory / "maxent.lambdas").write_bytes(fitted)
        return lambda frame: MaxEnt.predict(fitted, frame, predictors, jar)
    raise ValueError(f"Unknown model: {model}")


def load_models(directory, predictors, jar):
    """Load a species' three fitted models and their predictor order."""
    import json
    import joblib
    from tensorflow import keras
    from xgboost import XGBClassifier
    import ANN
    import MaxEnt
    import XGBoost

    if list(predictors) != json.loads((directory / "predictors.json").read_text()):
        raise ValueError(f"Predictor names or order differ from the fitted models in {directory}.")
    imputer, scaler = joblib.load(directory / "ann_preprocessing.joblib")
    ann = (keras.models.load_model(directory / "ann.keras", compile=False), imputer, scaler)
    maxent = (directory / "maxent.lambdas").read_bytes()
    xgb = XGBClassifier()
    xgb.load_model(str(directory / "xgboost.json"))
    return {"ANN": lambda frame: ANN.predict(ann, frame, predictors),
            "MaxEnt": lambda frame: MaxEnt.predict(maxent, frame, predictors, jar),
            "XGBoost": lambda frame: XGBoost.predict(xgb, frame, predictors)}

def mean_ensemble(ann, maxent, xgboost):
    """Equal-weight arithmetic mean of three suitability scores."""
    return np.mean(np.stack([ann, maxent, xgboost]), axis=0)


def metrics(presence, score):
    """ROC AUC and maximum TSS on the evaluation records."""
    y, s = np.asarray(presence), np.asarray(score)
    if not np.isfinite(s).all():
        raise ValueError("Validation predictions must be finite.")
    if len(np.unique(y)) != 2:
        return {"auc": np.nan, "max_tss": np.nan}
    fpr, tpr, _ = roc_curve(y, s)
    return {"auc": roc_auc_score(y, s), "max_tss": float(np.max(tpr - fpr))}


def static_predictors(annual, predictors):
    """Aggregate prepared annual environmental values to a long-term cell table."""
    landsat = [p for p in predictors if p.startswith("landsat_")]
    climate = [p for p in predictors if p.startswith("climate_")]
    stable = [p for p in predictors if p not in landsat + climate]
    reducers = {p: "median" for p in landsat} | {p: "mean" for p in climate}
    reducers.update({p: "first" for p in stable})
    return annual.groupby(CELL, as_index=False).agg(reducers)


def compare_fold(dynamic_train, annual_validation, static_train, longterm_validation,
                 annual_cells, predictors, fold, jar=None, settings_by_family=None):
    """Paired annual projections and unique-cell long-term validation for one fold.

    Static predictor columns use the same names as their annual counterparts.
    """
    check_folds(dynamic_train, annual_validation, static_train, longterm_validation)
    for data in (dynamic_train, static_train):
        if data.fold.eq(fold).any():
            raise ValueError("Outer fold found in fitting data.")
    for data in (annual_validation, longterm_validation):
        if not data.fold.eq(fold).all():
            raise ValueError("Validation data must belong to the outer fold.")
    annual = annual_validation[CELL_YEAR + ["presence"]].reset_index(drop=True).copy()
    longterm = longterm_validation[CELL + ["presence"]].reset_index(drop=True).copy()
    if longterm.duplicated(CELL).any():
        raise ValueError("Long-term validation requires unique cells.")
    frames = []
    for year in YEARS:
        env = annual_cells.loc[annual_cells.year == year, CELL + list(predictors)]
        frames.append(longterm[CELL].merge(env, on=CELL, how="left", validate="one_to_one"))
    valid = np.logical_and.reduce([np.isfinite(f[predictors]).all(axis=1).to_numpy() for f in frames])
    longterm = longterm.loc[valid].reset_index(drop=True)
    settings_by_family = settings_by_family or {}
    for family in MODELS:
        dyn, _ = fit_model(family, dynamic_train, predictors, fold, jar, comparison=True,
                           settings=settings_by_family.get(family))
        sta, _ = fit_model(family, static_train, predictors, fold, jar, comparison=True, static=True,
                           settings=settings_by_family.get(family))
        annual[f"dynamic_{family}"] = dyn(annual_validation)
        annual[f"static_{family}"] = sta(annual_validation)
        if valid.any():
            longterm[f"dynamic_{family}"] = np.mean([dyn(f.loc[valid]) for f in frames], axis=0)
            longterm[f"static_{family}"] = sta(longterm_validation.loc[valid])
        else:
            longterm[f"dynamic_{family}"] = np.empty(0)
            longterm[f"static_{family}"] = np.empty(0)
    return annual.assign(fold=fold), longterm.assign(fold=fold)

def comparison_table(annual, longterm):
    """Mean AUC across species-year fold means (annual) or species fold means."""
    annual, longterm = annual.copy(), longterm.copy()
    for frame in (annual, longterm):
        for variant in ("dynamic", "static"):
            columns = [f"{variant}_{m}" for m in MODELS]
            if not np.isfinite(frame[columns]).all().all():
                raise ValueError("Incomplete ensemble predictions.")
            frame[f"{variant}_Ensemble"] = frame[columns].mean(axis=1)
    scopes = [("Annual", annual, True)] + [
        (f"{a}–{b}", annual[annual.year.between(a, b)], False) for a, b in PERIODS
    ] + [("Long-term", longterm, False)]
    rows = []
    for label, frame, yearly in scopes:
        keys = ["species", "fold"] + (["year"] if yearly else [])
        for family in (*MODELS, "Ensemble"):
            fold_rows = []
            for key, sub in frame.groupby(keys):
                if sub.presence.nunique() != 2:
                    continue
                fold_rows.append(dict(zip(keys, key)) | {
                    v: roc_auc_score(sub.presence, sub[f"{v}_{family}"])
                    for v in ("dynamic", "static")})
            if not fold_rows:
                continue
            unit = ["species"] + (["year"] if yearly else [])
            avg = pd.DataFrame(fold_rows).groupby(unit)[["dynamic", "static"]].mean().mean()
            rows.append({"scale": label, "model": family, "dynamic_auc": avg.dynamic,
                         "static_auc": avg.static, "delta_auc": avg.dynamic - avg.static})
    return pd.DataFrame(rows)

def matched_validation(predictions):
    """Align identical validation records across model families."""
    keys = ["fold", *CELL_YEAR, "presence"]
    if set(predictions) != set(MODELS):
        raise ValueError("Supply validation predictions for all three model families.")
    merged = None
    for name in MODELS:
        frame = predictions[name][keys + ["score"]].copy()
        if frame.duplicated(keys[:-1]).any():
            raise ValueError(f"Duplicate validation cell-years in {name}.")
        if frame.empty or frame[keys].isna().any().any() or not frame.presence.isin([0, 1]).all():
            raise ValueError(f"Invalid validation records in {name}.")
        if not np.isfinite(frame.score).all():
            raise ValueError(f"Non-finite validation predictions in {name}.")
        frame = frame.rename(columns={"score": name}).set_index(keys).sort_index()
        if merged is None:
            merged = frame
        else:
            if not merged.index.equals(frame.index):
                raise ValueError(f"Validation records differ between ANN and {name}.")
            merged = merged.join(frame, validate="one_to_one")
    merged["Ensemble"] = merged[list(MODELS)].mean(axis=1)
    return merged.reset_index()


def ensemble_predictor(predictors_by_model):
    """Combine three fitted model prediction functions."""
    if set(predictors_by_model) != set(MODELS):
        raise ValueError("Supply all three model families.")
    def predict(data):
        return mean_ensemble(*(predictors_by_model[m](data) for m in MODELS))
    return predict
