"""Regression tests for the temporal estimands, spatial resampling and model inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import ANN
import MaxEnt
import counterfactual_attribution as cf
import ensemble as en
import tuning
from inputs import Study


class WorkflowTests(unittest.TestCase):
    def test_period_predictions(self):
        years = np.array(en.YEARS)
        temp = (years - years[0]) % 6
        temp = temp * np.where(years < 2019, 1, 2)
        grid = pd.DataFrame(dict(row=0, col=0, year=years, climate_tmean_mean=temp))
        early, late = cf.period_features(grid, ["climate_tmean_mean"])
        prediction = lambda frame: (frame.climate_tmean_mean.to_numpy() / 10) ** 2
        result = cf.attribute(prediction, early, late, {"temperature": ["climate_tmean_mean"]})
        scores = prediction(grid)[:, None]
        annual = en.mean_ensemble(scores, scores, scores)
        annual_mean_change = annual[-6:].mean(axis=0) - annual[:6].mean(axis=0)
        np.testing.assert_allclose(result.total_change, .5**2 - .25**2)
        np.testing.assert_allclose(result.temperature, result.total_change)
        np.testing.assert_allclose(annual_mean_change, scores[-6:].mean() - scores[:6].mean())
        self.assertNotAlmostEqual(result.total_change.iloc[0], annual_mean_change[0])

    def test_zone_draws_and_standardisation(self):
        blocks = np.array([3, 3, 7, 7, 7, 8])
        inside = np.array([1, 0, 1, 1, 0, 0], dtype=bool)
        contribution = np.array([-.02, -.04, -.04, -.06, -.09, -.12])
        warming = np.array([1., .5, 2., 1., 2., 1.])
        boot = cf.BlockBootstrap(blocks, n=20)
        rng = np.random.RandomState(42)
        expected = []
        for _ in range(20):
            indices = np.concatenate([np.flatnonzero(blocks == b) for b in rng.choice(np.unique(blocks), 3)])
            selected = indices[inside[indices]]
            expected.append(contribution[selected].mean() if len(selected) else np.nan)
        np.testing.assert_allclose(boot.means(contribution, inside), expected, equal_nan=True)
        reference = contribution[inside].mean() / warming[inside].mean()
        standardised = cf.temperature_comparison(warming, contribution, inside, boot)[2]
        self.assertAlmostEqual(standardised["inside"], reference)
        self.assertNotAlmostEqual(reference, (contribution[inside] / warming[inside]).mean())

    def test_validation_records_are_matched_by_cell_year(self):
        rows = pd.DataFrame(dict(year=[2007, 2008, 2009], row=[2, 2, 2], col=[3, 3, 3],
                                 fold=1, presence=[1, 0, 1], score=[.9, .1, .6]))
        inputs = {f: rows.sample(frac=1, random_state=i) for i, f in enumerate(en.MODELS)}
        paired = en.matched_validation(inputs).sort_values("year")
        np.testing.assert_allclose(paired.Ensemble, rows.score)

    def test_shared_background_sampling(self):
        rows = pd.DataFrame([
            dict(year=year, row=fold, col=col, fold=fold, x=col, y=fold, p=col)
            for year in (2007, 2008) for fold in en.FOLDS for col in range(25)
        ])
        species = en.SPECIES[0]
        occ = rows[rows.col == 0].assign(species=species)
        study = Study(rows, pd.DataFrame(), occ, rows, ["p"])
        shuffled = Study(rows, pd.DataFrame(), occ.sample(frac=1, random_state=8),
                         rows.sample(frac=1, random_state=9), ["p"])
        for outer in en.FOLDS:
            train, val = tuning.split(study, species, outer, outer, False)
            for training, expected in ((True, train), (False, val)):
                actual = en.sample_background(shuffled.presences(species), shuffled.target,
                                              ["p"], outer, training)
                pd.testing.assert_frame_equal(actual, expected)
            self.assertTrue(train.fold.ne(outer).all())
            self.assertTrue(val.fold.eq(outer).all())
            for held in en.FOLDS:
                if held == outer:
                    continue
                train, val = tuning.split(study, species, outer, held, True)
                repeat = tuning.split(shuffled, species, outer, held, True)
                for actual, expected in zip(repeat, (train, val)):
                    pd.testing.assert_frame_equal(actual, expected)
                self.assertFalse(train.fold.isin([outer, held]).any())
                self.assertTrue(val.fold.eq(held).all())

    def test_report_uses_identical_validation_records(self):
        rows = pd.DataFrame(dict(year=[2007, 2007, 2008, 2008], row=[2, 3, 2, 3], col=1,
                                 fold=1, presence=[1, 0, 0, 1]))
        scores = ([.8, .2, .4, .6], [.2, .8, .6, .4], [.7, .3, .1, .9])
        by_family = {family: pd.concat([rows.assign(species=sp, score=score)
                     for sp in en.SPECIES], ignore_index=True).sample(frac=1, random_state=i)
                     for i, (family, score) in enumerate(zip(en.MODELS, scores))}
        with TemporaryDirectory() as tmp:
            tuning.report_predictions(by_family, Path(tmp))
            report = pd.read_csv(Path(tmp) / "fold_metrics.csv")
            self.assertEqual(len(report), len(en.SPECIES) * 4)
            self.assertTrue(report.n.eq(len(rows)).all())
            for name, score in zip((*en.MODELS, "Ensemble"), (*scores, np.mean(scores, axis=0))):
                expected = en.metrics(rows.presence, score)
                for metric, value in expected.items():
                    np.testing.assert_allclose(report.loc[report.model == name, metric], value)

    def test_validation_mismatch_fails(self):
        rows = pd.DataFrame(dict(year=2007, row=[2, 3], col=1, fold=1,
                                 presence=[1, 0], score=[.9, .1]))
        for altered in (rows.iloc[:1], rows.assign(presence=[0, 0]),
                        rows.assign(score=[.9, np.nan]), pd.concat([rows, rows.iloc[:1]])):
            inputs = dict.fromkeys(en.MODELS, rows)
            inputs["XGBoost"] = altered
            with self.assertRaises(ValueError):
                en.matched_validation(inputs)

    def test_ann_training_duration(self):
        rows = pd.DataFrame(dict(row=np.arange(8), col=0, fold=np.repeat([1, 2, 3, 4], 2),
                                 presence=np.tile([0, 1], 4), x=np.arange(8)))
        def folded_call(train, validation, predictors, settings, seed):
            self.assertTrue(set(train.fold).isdisjoint(validation.fold))
            self.assertEqual(set(train.fold) | set(validation.fold), set(rows.fold))
            return None, 17
        with patch.object(ANN, "fit_inner", side_effect=folded_call), patch.object(ANN, "_fit") as refit:
            ANN.fit(rows, ["x"])
            args = refit.call_args.args
            self.assertIs(args[0], rows)
            self.assertEqual(args[4], 17)
            self.assertEqual(len(args), 5)

    def test_selected_candidate_uses_the_training_subsample_for_duration(self):
        rows = pd.DataFrame(dict(p=range(100), presence=np.tile([0, 1], 50)))
        with patch.object(ANN, "_train", side_effect=[(None, 9), (None, 9)]) as train:
            _, duration = ANN.fit_selected(rows, ["p"], tuning.SELECTED["ANN"], seed=42, max_epochs=50, patience=5)
        first, final = [call.args for call in train.call_args_list]
        self.assertEqual((len(first[0]), len(first[5][0]), len(final[0])), (85, 15, 100))
        self.assertEqual((first[4], first[6], final[4], duration), (50, 5, 9, 9))

    def test_published_grids(self):
        xgb, _ = tuning.candidates("XGBoost")
        mx, _ = tuning.candidates("MaxEnt")
        ann, ranks = tuning.candidates("ANN")
        self.assertEqual((len(ann), len(xgb), len(mx)), (486, 24, 30))
        self.assertEqual({cfg["batch_size"] for cfg in ann.values()}, {2048, 4092, 8192})
        self.assertIn(tuning.SELECTED["ANN"], ann.values())
        self.assertEqual(ranks["cfg_001"], 448)
        self.assertIn(tuning.SELECTED["MaxEnt"], mx.values())
        self.assertEqual(xgb["xgb_010"], tuning.SELECTED["XGBoost"])

    def test_order_of_maxent_grid_rows(self):
        values = (np.arange(517) % 17) / 17
        frame = pd.DataFrame({"temperature": values})
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "layers"
            shape = MaxEnt._projection_grid(directory, frame, ["temperature"])
            result = MaxEnt._read_projection(directory / "temperature.asc", shape, len(frame))
        np.testing.assert_allclose(result, values)

    def test_static_reducers(self):
        grid = pd.DataFrame(dict(row=0, col=0, year=[2007, 2008, 2009],
                                 climate_A=[0, 2, 10], landsat_A=[0, 2, 10], soil_A=.5, soil_B=.5))
        names = ["climate_A", "landsat_A", "soil_A", "soil_B"]
        result = en.static_predictors(grid, names)
        np.testing.assert_allclose(result[names].iloc[0], [4, 2, .5, .5])


if __name__ == "__main__":
    unittest.main()
