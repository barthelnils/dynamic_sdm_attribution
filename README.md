# Dynamic SDM attribution

Python workflow for dynamic ensemble species distribution modelling and counterfactual attribution of habitat suitability change. 

## Installation

```sh
conda create -n sdm python=3.9.21 pip
conda activate sdm
python -m pip install -r requirements.txt
```

MaxEnt requires Java and the [MaxEnt JAR](https://biodiversityinformatics.amnh.org/open_source/maxent/). Supply its path via `--jar` or set `MAXENT_JAR`. Optional raster preparation requires GDAL with NumPy support (GDAL 3.10.2 in the study environment).

## Inputs

Place the following prepared tables in `data/` (CSV or gzip-compressed CSV):

| Table | Required columns |
| --- | --- |
| `annual_grid` | `year`, `row`, `col`, environmental predictors |
| `cells` | `row`, `col`, `x`, `y` (metres), `fold` (1–5), `block_id`, `inside` (0/1) |
| `occurrences` | `species` (scientific binomial), `year`, `row`, `col` |
| `target_group` | `year`, `row`, `col` |


The raster filenames are defined in `prepare.py`; the block layer requires `block_id` and `cv_fold`.

## Usage

```sh
python run.py check
python run.py fit --jar software/maxent.jar --out results/run1
python run.py compare --jar software/maxent.jar --out results/run1
python run.py change --jar software/maxent.jar --out results/run1
```

The commands check inputs, fit and validate models, compare dynamic and static training, and calculate suitability change and environmental contributions, respectively. `change` uses the models saved by `fit`. Selected settings are in `config/selected_models.json`.

Optional nested hyperparameter tuning:

```sh
python run.py tune --model ANN --out results/run1
python run.py tune --model MaxEnt --jar software/maxent.jar --out results/run1
python run.py tune --model XGBoost --out results/run1
python run.py nested-report --out results/run1
```

Nested evaluation results are saved in `tuning/performance/`; evaluation with fixed settings is saved in `fit/performance/` and `compare/`. Use `fit --settings results/run1/tuning/performance/pooled_settings.json` to fit the configurations derived from tuning. See `python run.py --help` and each subcommand's `--help` for options. Use new output directories for new analyses; rerunning a stage can replace its existing outputs.
