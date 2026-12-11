"""Run the spatial validation, temporal comparison and habitat-change analyses."""
import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import counterfactual_attribution as cf
import ensemble as en
import tuning
from inputs import load_study, require_domains
from settings import CONFIG_DIR, SELECTED, TUNING_EPOCHS, TUNING_PATIENCE


@contextmanager
def stage(path):
    """Publish a complete analysis directory after its outputs have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as tmp:
        new = Path(tmp) / "new"
        new.mkdir()
        yield new
        (new / "COMPLETE").touch()
        previous = Path(tmp) / "previous"
        if path.exists():
            if not (path / "COMPLETE").is_file():
                raise FileExistsError(f"Existing directory is not a completed analysis output: {path}")
            path.rename(previous)
        try:
            new.rename(path)
        except OSError:
            if previous.exists() and not path.exists():
                previous.rename(path)
            raise


def species_dir(root, species):
    return root / species.replace(" ", "_")


def fit(study, jar, out, settings):
    by_family = {family: [] for family in en.MODELS}
    epoch_rows = []
    for species in en.SPECIES:
        print(f"Fitting {species}", flush=True)
        occ = study.presences(species)
        folder = species_dir(out / "models", species)
        folder.mkdir(parents=True)
        (folder / "predictors.json").write_text(json.dumps(study.predictors, indent=2) + "\n")
        for family in en.MODELS:
            pred, rows, epochs = en.spatial_cv(family, occ, study.target, study.predictors, jar, species,
                                               settings=settings[family])
            by_family[family].append(pred.assign(species=species))
            en.fit_final(family, rows, study.predictors, epochs, jar, species, folder, settings=settings[family])
            if family == "ANN":
                evaluated_folds = pred.fold.unique()
                if len(evaluated_folds) != len(epochs):
                    raise ValueError("ANN epoch counts must match the evaluated folds.")
                epoch_rows.extend(dict(species=species, fold=int(fold), epochs=int(n))
                                  for fold, n in zip(evaluated_folds, epochs))
    pd.DataFrame(epoch_rows).to_csv(out / "ann_epochs.csv", index=False)
    by_family = {f: pd.concat(parts, ignore_index=True) for f, parts in by_family.items()}
    for family, frame in by_family.items():
        frame.to_csv(out / f"{family}_predictions.csv.gz", index=False)
    tuning.report_predictions(by_family, out / "performance")


def compare(study, jar, out, settings):
    static = en.static_predictors(study.grid, study.predictors)

    def static_rows(frame):
        return frame[en.CELL + ["fold", "x", "y"]].drop_duplicates(en.CELL).merge(
            static, on=en.CELL, validate="one_to_one", sort=False)

    bg_static = static_rows(study.target)
    annual, longterm = [], []
    for species in en.SPECIES:
        print(f"Comparing dynamic and static models for {species}", flush=True)
        occ = study.presences(species)
        occ_static = static_rows(occ)
        for fold in en.FOLDS:
            train = en.sample_background(occ, study.target, study.predictors, fold, True)
            val = en.sample_background(occ, study.target, study.predictors, fold, False)
            st = en.sample_background(occ_static, bg_static, study.predictors, fold, True, static=True)
            sv = en.sample_background(occ_static, bg_static, study.predictors, fold, False, static=True)
            if any(frame.presence.nunique() != 2 for frame in (train, val, st)):
                continue
            a, long = en.compare_fold(train, val, st, sv, study.grid, study.predictors, fold, jar, settings)
            annual.append(a.assign(species=species))
            longterm.append(long.assign(species=species))
    a, long = pd.concat(annual, ignore_index=True), pd.concat(longterm, ignore_index=True)
    a.to_csv(out / "annual_predictions.csv.gz", index=False)
    long.to_csv(out / "longterm_predictions.csv.gz", index=False)
    en.comparison_table(a, long).to_csv(out / "temporal_auc.csv", index=False)
    species_tables = [en.comparison_table(sub, long[long.species == sp]).assign(species=sp)
                      for sp, sub in a.groupby("species")]
    pd.concat(species_tables).to_csv(out / "species_temporal_auc.csv", index=False)


def change(study, jar, models_root, out):
    require_domains(study.predictors)
    early, late = cf.period_features(study.grid, study.predictors)
    cells = study.cells.set_index(en.CELL).loc[early.index]
    inside = cells.inside.to_numpy()
    bootstrap = cf.BlockBootstrap(cells.block_id)
    warming = late.climate_tmean_mean - early.climate_tmean_mean
    groups = {**cf.GROUPS, **cf.individual_groups(study.predictors)}
    summaries, contrasts, temperatures, species_results = [], [], [], []

    def summarise(name, frame):
        for variable in ["total_change", *groups]:
            rows, contrast = cf.zone_summaries(frame[variable], inside, bootstrap)
            summaries.extend(dict(species=name, quantity=variable, **row) for row in rows)
            contrasts.append(dict(species=name, quantity=variable, **contrast))
        rows = cf.temperature_comparison(warming, frame["temperature"], inside, bootstrap)
        temperatures.extend(dict(species=name, **row) for row in rows)

    for species in en.SPECIES:
        print(f"Projecting early and late conditions for {species}", flush=True)
        models = en.load_models(species_dir(models_root, species), study.predictors, jar)
        table = cf.attribute(en.ensemble_predictor(models), early, late, groups)
        table.to_csv(out / f"{species.replace(' ', '_')}.csv.gz")
        summarise(species, table)
        species_results.append(table)
    mean = cf.multispecies_mean(species_results)
    mean.join(cells[["x", "y", "inside", "block_id"]]).to_csv(out / "multispecies_cells.csv.gz")
    summarise("Multispecies mean", mean)
    pd.DataFrame(summaries).to_csv(out / "zone_summaries.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "inside_outside.csv", index=False)
    pd.DataFrame(temperatures).to_csv(out / "temperature_per_degree.csv", index=False)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    help_text = {
        "check": "Check the prepared tables and print species coverage.",
        "tune": "Select configurations by nested five-fold spatial validation.",
        "nested-report": "Combine the three tuning runs' held-out predictions.",
        "fit": "Validate the selected settings and save full-data species models.",
        "compare": "Compare dynamic and static model performance at three temporal scales.",
        "change": "Attribute suitability change between early and late mean conditions.",
    }
    for name, description in help_text.items():
        sub = commands.add_parser(name, help=description, description=description)
        if name != "nested-report":
            sub.add_argument("--data", type=Path, default=Path("data"), help="Directory of prepared tables.")
        if name != "check":
            sub.add_argument("--out", type=Path, default=Path("results"), help="Analysis output root.")
        if name not in ("check", "nested-report"):
            sub.add_argument("--jar", type=Path, default=os.environ.get("MAXENT_JAR"),
                             help="Path to maxent.jar (or set MAXENT_JAR).")
        if name in ("fit", "compare"):
            sub.add_argument("--settings", type=Path, default=CONFIG_DIR / "selected_models.json",
                             help="Settings JSON for the three model families.")
        if name == "tune":
            sub.add_argument("--model", choices=en.MODELS, required=True)
            sub.add_argument("--candidates", type=Path, help="Candidate settings CSV.")
            sub.add_argument("--parts", type=int, default=1, help="Number of parallel candidate partitions.")
            sub.add_argument("--part", type=int, help="Score this partition (1-based). Omit to combine all parts.")
            sub.add_argument("--ann-epochs", type=int, default=TUNING_EPOCHS, help="ANN tuning epoch cap.")
            sub.add_argument("--ann-patience", type=int, default=TUNING_PATIENCE, help="ANN tuning patience.")
            sub.add_argument("--ann-validation-fraction", type=float, default=.15, help="Training subsample for ANN duration.")
            sub.add_argument("--fold", type=int, choices=en.FOLDS, help="Run a single outer iteration.")
    args = parser.parse_args()
    if args.command == "nested-report":
        with stage(args.out / "tuning" / "performance") as dest:
            tuning.report_nested(args.out / "tuning", dest)
        return
    need_jar = args.command not in ("check", "tune") or (args.command == "tune" and args.model == "MaxEnt")
    if need_jar and (args.jar is None or not args.jar.is_file()):
        parser.error("Supply --jar with the path to maxent.jar or set MAXENT_JAR.")
    if args.command == "tune":
        configs, ranks = tuning.candidates(args.model, args.candidates)
        if not 1 <= args.parts <= len(configs) or (args.part is not None and not 1 <= args.part <= args.parts):
            parser.error("Use 1 <= part <= parts <= number of candidates.")
        if args.ann_epochs < 1 or args.ann_patience < 0 or not 0 <= args.ann_validation_fraction < 1:
            parser.error("ANN tuning requires positive epochs, nonnegative patience and a validation fraction in [0, 1).")
    study = load_study(args.data)
    if args.command == "check":
        for name in en.SPECIES:
            print(name, study.presences(name).groupby("fold").size().to_dict())
        print(f"{len(study.cells):,} cells, {len(study.predictors)} predictors, {len(study.target):,} target-group cell-years")
        return
    if args.command == "tune":
        for fold in ([args.fold] if args.fold else en.FOLDS):
            print(f"Tuning {args.model}, outer fold {fold}", flush=True)
            tuning.tune(study, args.model, configs, ranks, fold, args.jar, args.out, stage,
                        args.parts, args.part, args.ann_epochs, args.ann_patience, args.ann_validation_fraction)
        return
    with stage(args.out / args.command) as dest:
        if args.command == "change":
            models_root = args.out / "fit" / "models"
            if not (models_root.parent / "COMPLETE").is_file():
                parser.error("Run fit with the same output root to generate the species models.")
            change(study, args.jar, models_root, dest)
        else:
            settings = json.loads(args.settings.read_text())
            if set(settings) != set(en.MODELS) or any(set(settings[f]) != set(SELECTED[f]) for f in en.MODELS):
                parser.error("The settings JSON must supply all parameters for ANN, MaxEnt and XGBoost.")
            (dest / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
            {"fit": fit, "compare": compare}[args.command](study, args.jar, dest, settings)


if __name__ == "__main__":
    main()
