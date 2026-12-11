"""Feed-forward neural network for presence and target-group background records."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from settings import MAX_EPOCHS, PATIENCE, SELECTED


def build_model(n_features, settings):
    from tensorflow import keras

    layers = [keras.layers.Input(shape=(n_features,))]
    for units in settings["hidden_layers"]:
        layers.append(keras.layers.Dense(units, activation="relu",
                                       kernel_regularizer=keras.regularizers.l1(settings["l1"])))
        if settings["dropout"] > 0:
            layers.append(keras.layers.Dropout(settings["dropout"]))
    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=settings["learning_rate"]),
                  loss="binary_crossentropy")
    return model


def _prepare(train, predictors):
    X = train[predictors].to_numpy(dtype=np.float32)
    y = train.presence.to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both response classes are required for fitting.")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    return scaler.fit_transform(imputer.fit_transform(X)), y, imputer, scaler


def _train(X, y, settings, seed, epochs, validation=None, patience=PATIENCE):
    from tensorflow import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_model(X.shape[1], settings)
    kwargs = {}
    if validation is not None:
        kwargs["validation_data"] = validation
        kwargs["callbacks"] = [keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, mode="min", restore_best_weights=True)]
    history = model.fit(X, y, epochs=epochs, batch_size=settings["batch_size"], verbose=0, **kwargs)
    if validation is None:
        return model, epochs
    losses = np.asarray(history.history["val_loss"])
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite validation loss during ANN training.")
    return model, int(losses.argmin()) + 1


def _fit(train, predictors, settings, seed, epochs):
    X, y, imputer, scaler = _prepare(train, predictors)
    model, _ = _train(X, y, settings, seed, epochs)
    return (model, imputer, scaler), epochs


def fit_inner(train, validation, predictors, settings, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """Fit one candidate on an inner training split and retain its best epoch."""
    X, y, imputer, scaler = _prepare(train, predictors)
    val = scaler.transform(imputer.transform(validation[predictors].to_numpy(dtype=np.float32)))
    model, duration = _train(X, y, settings, seed, max_epochs, (val, validation.presence.to_numpy()), patience)
    return (model, imputer, scaler), duration


def fit_selected(train, predictors, settings, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                 validation_fraction=0.15):
    """Select training duration on a training subsample and refit the selected candidate."""
    X, y, imputer, scaler = _prepare(train, predictors)
    duration = max_epochs
    if validation_fraction and len(y) >= 10:
        idx = np.arange(len(y))
        if np.min(np.bincount(y)) >= 2:
            fit_idx, val_idx = train_test_split(idx, test_size=validation_fraction,
                                                stratify=y, random_state=seed)
        else:
            idx = np.random.RandomState(seed).permutation(idx)
            n_val = max(1, round(len(y) * validation_fraction))
            val_idx, fit_idx = idx[:n_val], idx[n_val:]
        if len(np.unique(y[val_idx])) == 2:
            _, duration = _train(X[fit_idx], y[fit_idx], settings, seed, max_epochs,
                                 (X[val_idx], y[val_idx]), patience)
    model, _ = _train(X, y, settings, seed + 12345, duration)
    return (model, imputer, scaler), duration


def fit(train, predictors, seed=42, settings=None):
    """Choose the epoch count on an internal spatial split and refit the training data."""
    settings = SELECTED["ANN"] if settings is None else settings
    if train.groupby(["row", "col"]).fold.nunique().gt(1).any():
        raise ValueError("Each raster cell must belong to one fold.")
    for fold in np.random.default_rng(seed).permutation(sorted(train.fold.unique())):
        inner_train, inner_val = train[train.fold != fold], train[train.fold == fold]
        if inner_train.presence.nunique() == inner_val.presence.nunique() == 2:
            _, epochs = fit_inner(inner_train, inner_val, predictors, settings, seed)
            return _fit(train, predictors, settings, seed, epochs)
    raise ValueError("No internal spatial split contains both response classes.")


def fit_final(data, predictors, fold_epochs, seed=42, settings=None):
    """Fit all records for the median epoch count selected in spatial validation."""
    counts = np.asarray(fold_epochs)
    if not counts.size or not np.isfinite(counts).all() or (counts < 1).any():
        raise ValueError("Supply the positive epoch counts selected for this species.")
    settings = SELECTED["ANN"] if settings is None else settings
    fitted, _ = _fit(data, predictors, settings, seed, int(np.median(counts)))
    return fitted


def predict(fitted, data, predictors):
    model, imputer, scaler = fitted
    X = scaler.transform(imputer.transform(data[predictors].to_numpy(dtype=np.float32)))
    return model.predict(X, verbose=0).ravel()
