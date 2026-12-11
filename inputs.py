"""Read the analysis tables and match species records to their grid cells and years."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from counterfactual_attribution import GROUPS
from ensemble import CELL, CELL_YEAR, FOLDS, SPECIES, YEARS, check_folds

CELL_FIELDS = [*CELL, "x", "y", "fold", "block_id", "inside"]
RESERVED = {*CELL_FIELDS, "year", "species", "presence", "score", "cell_id"}

def read_table(directory, name):
    choices = [p for suffix in (".csv", ".csv.gz") if (p := Path(directory) / (name + suffix)).is_file()]
    if len(choices) != 1:
        raise ValueError(f"Supply exactly one {name}.csv or {name}.csv.gz in {directory}.")
    return pd.read_csv(choices[0])

def require_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(sorted(missing))}.")

def integers(frame, columns, name):
    for col in columns:
        values = pd.to_numeric(frame[col], errors="raise")
        if not (np.isfinite(values) & values.eq(np.floor(values))).all():
            raise ValueError(f"{name}.{col} must contain finite integers.")
        frame[col] = values.astype("int64")

def match(frame, lookup, keys, label):
    joined = frame.merge(lookup, on=keys, how="left", validate="many_to_one", indicator=True, sort=False)
    if joined["_merge"].ne("both").any():
        example = joined.loc[joined["_merge"].ne("both"), keys].iloc[0].to_dict()
        raise ValueError(f"{label} lacks a matching grid record at {example}.")
    return joined.drop(columns="_merge")

@dataclass
class Study:
    grid: pd.DataFrame
    cells: pd.DataFrame
    occurrences: pd.DataFrame
    target: pd.DataFrame
    predictors: list

    def presences(self, species):
        frame = self.occurrences.loc[self.occurrences.species == species].drop(columns="species")
        if frame.empty:
            raise ValueError(f"No focal occurrences for {species}.")
        return frame

def load_study(directory):
    grid = read_table(directory, "annual_grid")
    require_columns(grid, CELL_YEAR, "annual_grid")
    integers(grid, CELL_YEAR, "annual_grid")
    predictors = [col for col in grid if col not in CELL_YEAR]
    if not predictors or RESERVED.intersection(predictors):
        raise ValueError("annual_grid must contain only grid keys and environmental predictors.")
    for col in predictors:
        grid[col] = pd.to_numeric(grid[col], errors="raise").replace([np.inf, -np.inf], np.nan)
    if grid.duplicated(CELL_YEAR).any() or set(grid.year) != set(YEARS):
        raise ValueError("Supply unique cell-year records spanning 2007–2024.")
    stable = [c for c in predictors if not c.startswith(("climate_", "landsat_"))]
    if stable and grid.groupby(CELL)[stable].nunique().gt(1).any().any():
        raise ValueError("A static predictor varies among years within a grid cell.")

    cells = read_table(directory, "cells")
    require_columns(cells, CELL_FIELDS, "cells")
    cells = cells[CELL_FIELDS].copy()
    integers(cells, CELL + ["fold", "block_id"], "cells")
    for col in ["x", "y"]:
        cells[col] = pd.to_numeric(cells[col], errors="raise")
    if cells.duplicated(CELL).any() or not np.isfinite(cells[["x", "y"]]).all().all():
        raise ValueError("Expected one pair of finite cell-centre coordinates per cell.")
    if not cells.inside.isin([True, False, 0, 1]).all():
        raise ValueError("cells.inside must contain only 0 and 1 or Boolean values.")
    cells["inside"] = cells.inside.astype(bool)
    if not cells.block_id.gt(0).all() or set(cells.fold) != set(FOLDS):
        raise ValueError("Supply positive block IDs and all five spatial folds.")
    if cells.groupby("block_id").fold.nunique().gt(1).any():
        raise ValueError("Each 40 km block must belong to one fold.")
    if not pd.MultiIndex.from_frame(grid[CELL]).isin(pd.MultiIndex.from_frame(cells[CELL])).all():
        raise ValueError("Each annual grid cell needs a row in cells.")

    def observations(name, focal):
        records = read_table(directory, name)
        keys = (["species"] if focal else []) + CELL_YEAR
        require_columns(records, keys, name)
        records = records[keys].copy()
        integers(records, CELL_YEAR, name)
        if not records.year.isin(YEARS).all():
            raise ValueError(f"{name} contains records outside 2007–2024.")
        if focal and not records.species.isin(SPECIES).all():
            raise ValueError("Use the focal species' binomials in occurrences.")
        records = records.drop_duplicates(keys)
        records = match(records, cells[CELL + ["fold", "x", "y"]], CELL, name)
        return match(records, grid, CELL_YEAR, name)

    occ, target = observations("occurrences", True), observations("target_group", False)
    check_folds(occ, target)
    return Study(grid, cells, occ, target, predictors)


def require_domains(predictors):
    require_columns(pd.DataFrame(columns=predictors), [p for group in GROUPS.values() for p in group],
                    "attribution predictors")
