"""Nested spatial cross-validation and species-balanced selection of model settings."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ensemble import CELL_YEAR, FOLDS, MODELS, SPECIES, fit_model, matched_validation, metrics, sample_background
from settings import CONFIG_DIR, SEED, SELECTED


def candidates(family, path=None):
    if path is None:
        path = CONFIG_DIR / f"{family.lower()}_candidates.csv"
    frame = pd.read_csv(path)
    if "config_id" not in frame or frame.empty or frame.config_id.isna().any() or frame.config_id.duplicated().any():
        raise ValueError("Candidates need unique, non-empty config_id values.")
    if family == "ANN" and "hidden_layers_json" in frame:
        frame["hidden_layers"] = frame["hidden_layers_json"]
    keys = list(SELECTED[family])
    missing = set(keys) - set(frame)
    if missing:
        raise ValueError(f"{family} candidate table lacks {sorted(missing)}.")
    configs = {}
    for record in frame.to_dict("records"):
        cfg = {key: record[key] for key in keys}
        if family == "ANN":
            layers = json.loads(cfg["hidden_layers"])
            if not isinstance(layers, list) or not layers or any(type(n) is not int or n < 1 for n in layers):
                raise ValueError("hidden_layers_json must be a JSON list of positive integers.")
            cfg["hidden_layers"] = layers
        if family == "MaxEnt" and any(type(cfg[k]) is not bool for k in keys if k != "betamultiplier"):
            raise ValueError("MaxEnt feature flags must contain True or False.")
        for k, v in cfg.items():
            if k != "hidden_layers" and not np.isfinite(v):
                raise ValueError(f"Non-finite {k} in {record['config_id']}.")
        configs[str(record["config_id"])] = cfg
    ranks = {}
    if "simplicity_score" in frame:
        ranks = dict(zip(frame.config_id.astype(str), pd.to_numeric(frame.simplicity_score)))
        if not np.isfinite(list(ranks.values())).all():
            raise ValueError("simplicity_score must contain finite values.")
    if family == "ANN":
        ranks = {name: sum(cfg["hidden_layers"]) for name, cfg in configs.items()}
    return configs, ranks


def split(study, species, outer, held, inner):
    available = [f for f in FOLDS if f != outer or not inner]
    occ = study.presences(species)
    occ = occ.loc[occ.fold.isin(available)]
    target = study.target.loc[study.target.fold.isin(available)]
    seed_offset = 1_000_000 + 100_000 * outer if inner else 0
    return [sample_background(occ, target, study.predictors, held, training,
                              seed_offset=seed_offset)
            for training in (True, False)]


def choose(inner, ranks):
    eligible = inner.loc[inner.auc.notna()]
    if eligible.empty:
        raise ValueError("No inner validation split contains both classes.")
    scores = ["auc", "pr_auc", "max_tss"]
    species_means = eligible.groupby(["config_id", "species"])[scores].mean()
    summary = species_means.groupby(level="config_id").mean()
    summary["n_species"] = species_means.groupby(level="config_id").size()
    if not summary.n_species.eq(len(SPECIES)).all():
        raise ValueError("Every candidate needs an evaluable inner split for each study species.")
    nearby = summary[summary.auc >= summary.auc.max() - 0.005].copy()
    if len(nearby) > 1 and not ranks:
        raise ValueError("Several candidates are within 0.005 AUC. Supply their study simplicity_score values.")
    nearby["simplicity_score"] = [ranks.get(name, 0) for name in nearby.index]
    ordered = nearby.sort_values(["simplicity_score", "pr_auc", "max_tss", "auc"],
                                 ascending=[True, False, False, False], kind="stable")
    return ordered.index[0], summary.reset_index()


def model_seed(family, config_id, outer, held, species_index, inner):
    if family == "MaxEnt":
        return SEED
    if family == "XGBoost":
        idx = int(config_id.rsplit("_", 1)[-1])
        return SEED + (1_000_000 if inner else 2_000_000) + idx + 10_000 * outer + 1_000 * held
    base = SEED + 100_000 * species_index + 10_000 * outer
    return base + 1_000 * held + int(config_id.split("_")[1]) if inner else base


def score_inner(study, family, configs, outer, jar, max_epochs, patience):
    records = []
    for i, species in enumerate(SPECIES):
        for inner_fold in FOLDS:
            if inner_fold == outer:
                continue
            train, val = split(study, species, outer, inner_fold, True)
            for name, cfg in configs.items():
                row = dict(config_id=name, species=species, outer_fold=outer, inner_fold=inner_fold,
                           n_train=len(train), n_val=len(val), auc=np.nan, pr_auc=np.nan, max_tss=np.nan)
                if train.presence.nunique() == val.presence.nunique() == 2:
                    seed = model_seed(family, name, outer, inner_fold, i, True)
                    if family == "ANN":
                        import ANN
                        fitted, row["best_epoch"] = ANN.fit_inner(train, val, study.predictors, cfg, seed, max_epochs, patience)
                        scores = ANN.predict(fitted, val, study.predictors)
                    else:
                        predict, _ = fit_model(family, train, study.predictors, inner_fold, jar,
                                               species=species, settings=cfg, seed=seed)
                        scores = predict(val)
                    row.update(metrics(val.presence, scores))
                    row["pr_auc"] = average_precision_score(val.presence, scores)
                records.append(row)

    return pd.DataFrame(records)


def evaluate_fold(study, family, configs, ranks, outer, jar, directory, inner, max_epochs, patience, fraction):
    inner.to_csv(directory / "inner_scores.csv", index=False)
    (directory / "candidates.json").write_text(json.dumps(configs, indent=2) + "\n")
    (directory / "simplicity.json").write_text(json.dumps(ranks, indent=2) + "\n")
    name, ranking = choose(inner, ranks)
    ranking.to_csv(directory / "inner_summary.csv", index=False)
    (directory / "selection.json").write_text(json.dumps(
        {"outer_fold": outer, "config_id": name, "settings": configs[name]}, indent=2) + "\n")

    scores_by_species = []
    for i, species in enumerate(SPECIES):
        train, val = split(study, species, outer, outer, False)
        if train.presence.nunique() != 2 or val.presence.nunique() != 2:
            continue
        seed = model_seed(family, name, outer, outer, i, False)
        if family == "ANN":
            import ANN
            model, epochs = ANN.fit_selected(train, study.predictors, configs[name], seed,
                                             max_epochs, patience, fraction)
            prediction = ANN.predict(model, val, study.predictors)
        else:
            predict, epochs = fit_model(family, train, study.predictors, outer, jar,
                                        species=species, settings=configs[name], seed=seed)
            prediction = predict(val)
        scores_by_species.append(val[CELL_YEAR + ["presence"]].assign(
            species=species, fold=outer, config_id=name, epochs=epochs, score=prediction))
    if not scores_by_species:
        raise ValueError(f"No evaluable outer records in fold {outer}.")
    predictions = pd.concat(scores_by_species, ignore_index=True)
    predictions.to_csv(directory / "outer_predictions.csv.gz", index=False)
    summary = [{"species": species, "fold": outer, "config_id": name, "n_val": len(frame),
                **metrics(frame.presence, frame.score),
                "pr_auc": average_precision_score(frame.presence, frame.score)}
               for species, frame in predictions.groupby("species")]
    pd.DataFrame(summary).to_csv(directory / "outer_scores.csv", index=False)


def report_predictions(by_family, output):
    """Report all model metrics on identical validation records."""
    output.mkdir(parents=True, exist_ok=True)
    if set(by_family) != set(MODELS):
        raise ValueError("Supply validation predictions for all three model families.")
    rows, common = [], []
    for species in SPECIES:
        individual = {f: frame.loc[frame.species == species] for f, frame in by_family.items()}
        matched = matched_validation(individual).assign(species=species)
        common.append(matched)
        for fold, sub in matched.groupby("fold"):
            for family in (*MODELS, "Ensemble"):
                rows.append(dict(species=species, fold=fold, model=family, n=len(sub),
                                 **metrics(sub.presence, sub[family])))
    pd.concat(common, ignore_index=True).to_csv(output / "matched_predictions.csv.gz", index=False)
    fold_table = pd.DataFrame(rows)
    fold_table.to_csv(output / "fold_metrics.csv", index=False)
    means = fold_table.groupby(["species", "model"])[["auc", "max_tss"]].mean().reset_index()
    means.to_csv(output / "species_metrics.csv", index=False)
    means.groupby("model")[["auc", "max_tss"]].mean().to_csv(output / "mean_metrics.csv")


def _signature(study, configs, ranks, outer, family, parts, max_epochs, patience):
    """Identify the candidate grid and training records shared by parallel jobs."""
    digest = hashlib.sha256()
    context = ["shared_background_v1", list(configs.items()), ranks, study.predictors, outer, family, parts, max_epochs, patience]
    digest.update(json.dumps(context, sort_keys=True).encode())
    for frame in (study.occurrences, study.target):
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def tune(study, family, configs, ranks, outer, jar, root, stage, parts, part, max_epochs, patience, fraction):
    dest = root / "tuning" / family / f"fold_{outer}"
    if parts == 1:
        with stage(dest) as directory:
            inner = score_inner(study, family, configs, outer, jar, max_epochs, patience)
            evaluate_fold(study, family, configs, ranks, outer, jar, directory, inner, max_epochs, patience, fraction)
        return
    signature = _signature(study, configs, ranks, outer, family, parts, max_epochs, patience)
    parts_dir = root / "tuning_parts" / family / f"fold_{outer}" / f"parts_{parts}"
    if part is not None:
        subset = dict(list(configs.items())[part-1::parts])
        with stage(parts_dir / f"part_{part}") as directory:
            inner = score_inner(study, family, subset, outer, jar, max_epochs, patience)
            inner.to_csv(directory / "inner_scores.csv", index=False)
            (directory / "signature.txt").write_text(signature)
        return
    scores = []
    for i in range(1, parts + 1):
        folder = parts_dir / f"part_{i}"
        if not (folder / "COMPLETE").is_file() or (folder / "signature.txt").read_text() != signature:
            raise ValueError(f"Missing or incompatible inner results in {folder}.")
        scores.append(pd.read_csv(folder / "inner_scores.csv"))
    inner = pd.concat(scores, ignore_index=True)
    keys = ["config_id", "species", "inner_fold"]
    if inner.duplicated(keys).any() or len(inner) != len(configs) * len(SPECIES) * (len(FOLDS) - 1):
        raise ValueError("Incomplete or duplicated inner-fold scores.")
    with stage(dest) as directory:
        evaluate_fold(study, family, configs, ranks, outer, jar, directory, inner, max_epochs, patience, fraction)


def report_nested(directory, output):
    """Aggregate outer predictions and select final configurations from all inner evaluations."""
    directory = Path(directory)
    by_family, selected = {}, {}
    for family in MODELS:
        outer_scores, inner_scores = [], []
        configs, ranks = None, None
        for fold in FOLDS:
            folder = directory / family / f"fold_{fold}"
            options = json.loads((folder / "candidates.json").read_text())
            priorities = json.loads((folder / "simplicity.json").read_text())
            if configs is not None and (configs != options or ranks != priorities):
                raise ValueError(f"The candidate settings differ across {family} folds.")
            configs, ranks = options, priorities
            outer_scores.append(pd.read_csv(folder / "outer_predictions.csv.gz"))
            inner_scores.append(pd.read_csv(folder / "inner_scores.csv"))
        by_family[family] = pd.concat(outer_scores, ignore_index=True)
        inner = pd.concat(inner_scores, ignore_index=True)
        if family == "ANN":
            outer_species = inner.groupby(["config_id", "outer_fold", "species"], as_index=False)[
                ["auc", "pr_auc", "max_tss"]].mean()
            best, _ = choose(outer_species, ranks)
        else:
            best, _ = choose(inner, ranks)
        selected[family] = configs[best]
    report_predictions(by_family, output)
    (output / "pooled_settings.json").write_text(json.dumps(selected, indent=2) + "\n")
