"""Environmental attribution and protected-area comparisons."""
import numpy as np
import pandas as pd
from ensemble import CELL, YEARS

GROUPS = {
    "temperature": ["climate_tmean_mean", "climate_tmean_anom", "climate_temp_range", "climate_temp_season"],
    "precipitation": ["climate_prec_sum", "climate_prec_anom", "climate_prec_season"],
    "indices": ["landsat_NDVI", "landsat_NDMI"],
    "reflectance": [f"landsat_{b}" for b in ("BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2")],
}


def period_features(annual, predictors):
    """Average each predictor over its available years within each six-year period."""
    if annual.duplicated(CELL + ["year"]).any():
        raise ValueError("Expected one environmental record per cell and year.")
    if set(annual.year.unique()) != set(YEARS):
        raise ValueError("Expected 2007–2024 annual predictors.")
    early = annual[annual.year.between(2007, 2012)].groupby(CELL)[predictors].mean()
    late = annual[annual.year.between(2019, 2024)].groupby(CELL)[predictors].mean()
    early, late = early.align(late, join="inner", axis=0)
    valid = early.notna().all(axis=1) & late.notna().all(axis=1)
    if not valid.any():
        raise ValueError("No complete early and late predictor vectors share a grid cell.")
    return early.loc[valid], late.loc[valid]


def attribute(predict, early, late, groups=GROUPS):
    """Late suitability minus suitability with a predictor group reset to early conditions."""
    if not early.index.equals(late.index) or not early.columns.equals(late.columns):
        raise ValueError("Early and late predictors must be aligned.")
    p_early, p_late = np.asarray(predict(early)), np.asarray(predict(late))
    result = pd.DataFrame({"early": p_early, "late": p_late,
                           "total_change": p_late - p_early}, index=early.index)
    for name, columns in groups.items():
        counterfactual = late.copy()
        counterfactual.loc[:, columns] = early[columns]
        result[name] = p_late - np.asarray(predict(counterfactual))
    return result


def individual_groups(predictors):
    return {p: [p] for p in predictors if p.startswith(("climate_", "landsat_"))}


def multispecies_mean(results):
    """Cell-wise mean of the seven species' contributions."""
    if len(results) != 7:
        raise ValueError("Expected seven species.")
    if any(not result.index.equals(results[0].index) or not result.columns.equals(results[0].columns) for result in results):
        raise ValueError("Species predictions must use identical cells and columns.")
    values = np.mean([r.to_numpy() for r in results], axis=0)
    return pd.DataFrame(values, index=results[0].index, columns=results[0].columns)


class BlockBootstrap:
    """Resample whole blocks and retain cell weights within each zone."""

    def __init__(self, blocks, n=500):
        blocks = np.asarray(blocks)
        if blocks.ndim != 1 or not len(blocks) or not np.all(blocks > 0):
            raise ValueError("Each cell needs a positive spatial block ID.")
        labels, self.codes = np.unique(blocks, return_inverse=True)
        self.n_blocks = len(labels)
        rng = np.random.RandomState(42)
        self.weights = np.array([np.bincount(rng.choice(self.n_blocks, self.n_blocks),
                                             minlength=self.n_blocks) for _ in range(n)])

    def means(self, values, zone):
        values, zone = np.asarray(values, dtype=float), np.asarray(zone, dtype=bool)
        if values.shape != self.codes.shape or zone.shape != values.shape:
            raise ValueError("Cells, block IDs and zone membership must be aligned.")
        if not zone.any() or not np.isfinite(values[zone]).all():
            raise ValueError("Zone summaries require cells with finite values.")
        codes = self.codes[zone]
        sizes = np.bincount(codes, minlength=self.n_blocks)
        totals = np.bincount(codes, weights=values[zone], minlength=self.n_blocks)
        denom = self.weights @ sizes
        return np.divide(self.weights @ totals, denom, out=np.full(denom.shape, np.nan),
                         where=denom > 0)


def _summary(draws):
    draws = np.asarray(draws)
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(draws, [2.5, 97.5])
    tail = min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0)))
    return lo, hi, tail


def zone_summaries(values, inside, bootstrap):
    values, inside = np.asarray(values), np.asarray(inside, dtype=bool)
    rows, draws = [], {}
    for name, mask in [("all", np.ones_like(inside)), ("inside", inside), ("outside", ~inside)]:
        draws[name] = bootstrap.means(values, mask)
        lo, hi, p = _summary(draws[name])
        zone = values[mask]
        rows.append(dict(zone=name, n_cells=len(zone), mean=float(zone.mean()),
                         median=float(np.median(zone)), mean_absolute=float(np.abs(zone).mean()),
                         percent_negative=100 * np.mean(zone < 0), percent_positive=100 * np.mean(zone > 0),
                         mean_ci_low=lo, mean_ci_high=hi, bootstrap_tail_probability=p))
    a, b = rows[1]["mean"], rows[2]["mean"]
    lo, hi, p = _summary(draws["inside"] - draws["outside"])
    contrast = dict(mean_inside=a, mean_outside=b, difference=a - b, ci_low=lo, ci_high=hi,
                    bootstrap_tail_probability=p,
                    relative_reduction_pct=100 * (1 - a / b) if a <= 0 and b < 0 else np.nan)
    return rows, contrast


def temperature_comparison(warming, contribution, inside, bootstrap):
    """Compute each zone's temperature contribution per degree as a ratio of zone means."""
    w, c = np.asarray(warming), np.asarray(contribution)
    inside = np.asarray(inside, dtype=bool)

    def ratio(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(b) > 1e-9, a / b, np.nan)

    estimates, draws = [], []
    for zone in (inside, ~inside):
        wz, cz = w[zone].mean(), c[zone].mean()
        wb, cb = bootstrap.means(w, zone), bootstrap.means(c, zone)
        estimates.append((wz, cz, float(ratio(cz, wz))))
        draws.append(np.array([wb, cb, ratio(cb, wb)]))
    rows = []
    for j, name in enumerate(("warming_deg_c", "temperature_contribution", "contribution_per_degree_c")):
        a, b = estimates[0][j], estimates[1][j]
        lo, hi, p = _summary(draws[0][j] - draws[1][j])
        rows.append(dict(quantity=name, inside=a, outside=b, difference=a-b, ci_low=lo, ci_high=hi,
                         bootstrap_tail_probability=p,
                         relative_reduction_pct=100 * (1 - a/b) if a <= 0 and b < 0 else np.nan))
    return rows
