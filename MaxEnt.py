"""Java MaxEnt fitting and cloglog projection of samples-with-data tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import subprocess

import numpy as np

from settings import SELECTED


def _swd(data, predictors, label, coordinate_mode):
    out = data[predictors].reset_index(drop=True).copy()
    if coordinate_mode == "spatial":
        x, y = data.x.to_numpy(), data.y.to_numpy()
    elif coordinate_mode == "index":
        x, y = np.arange(len(data)), np.zeros(len(data), dtype=int)
    else:
        raise ValueError("Unknown coordinate mode.")
    out.insert(0, "y", y)
    out.insert(0, "x", x)
    out.insert(0, "species", label)
    return out


def _java(arguments, directory):
    memory = int(os.environ.get("MAXENT_MEMORY_MB", "8192"))
    command = ["java", f"-Xmx{memory}m", "-Djava.awt.headless=true", *map(str, arguments)]
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"MaxEnt exited with code {result.returncode}.\n{result.stderr}\n{result.stdout}")


def fit(train, predictors, jar, species="species", coordinate_mode="spatial", settings=None,
        comparison=False):
    """Fit a presence-background model and retain its lambda coefficients for projection."""
    if set(train.presence.unique()) != {0, 1}:
        raise ValueError("Both response classes are required.")
    jar = Path(jar).resolve(strict=True)
    settings = SELECTED["MaxEnt"] if settings is None else settings
    label = re.sub(r"[^A-Za-z0-9_]+", "_", species)
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        output = root / "output"
        output.mkdir()
        for value, name in [(1, label), (0, "background")]:
            swd = _swd(train[train.presence == value], predictors, name, coordinate_mode)
            swd.to_csv(root / f"train_{value}.csv", index=False)
        options = [f"{key}={str(value).lower()}" for key, value in settings.items()]
        if not comparison:
            options.extend(["replicates=1", "replicatetype=Crossvalidate"])
        _java(["-jar", jar, f"samplesfile={root / 'train_1.csv'}",
               f"environmentallayers={root / 'train_0.csv'}", f"outputdirectory={output}",
               "outputformat=cloglog", "randomtestpoints=0", "randomseed=false",
               "askoverwrite=false", "redoifexists", "autorun", "visible=false", "responsecurves=false",
               "jackknife=false", "pictures=false", "plots=false", "warnings=false", *options], root)
        files = list(output.glob("*.lambdas"))
        if len(files) != 1:
            log = output / "maxent.log"
            detail = log.read_text(errors="replace")[-2000:] if log.exists() else ""
            raise RuntimeError(f"Expected one fitted lambda file, found {len(files)}. {detail}")
        return files[0].read_bytes()


def _projection_grid(directory, data, predictors):
    """Place the ordered prediction rows on a temporary rectangular feature grid."""
    width = min(len(data), 512)
    height = (len(data) + width - 1) // width
    header = f"ncols {width}\nnrows {height}\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999"
    directory.mkdir()
    for name in predictors:
        if not name or any(separator in name for separator in ("/", "\\", "\x00")):
            raise ValueError(f"Invalid MaxEnt layer name {name!r}.")
        values = data[name].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values == -9999):
            raise ValueError(f"MaxEnt projection requires finite predictor values in {name}.")
        layer = np.full(height * width, -9999.0)
        layer[:len(values)] = values
        np.savetxt(directory / (name + ".asc"), layer.reshape(height, width), fmt="%.9g",
                   header=header, comments="")
    return height, width


def _read_projection(path, shape, n):
    with path.open() as handle:
        header = dict(handle.readline().lower().split() for _ in range(6))
        if (int(header["nrows"]), int(header["ncols"])) != shape:
            raise ValueError("MaxEnt returned a different projection grid.")
        values = np.loadtxt(handle, ndmin=2)
    if values.shape != shape:
        raise ValueError("Incomplete MaxEnt projection grid.")
    scores = values.ravel()[:n]
    if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("MaxEnt returned invalid cloglog scores.")
    return scores


def predict(fitted, data, predictors, jar):
    """Project the fitted lambda coefficients and restore the order of the input rows."""
    if data.empty:
        return np.empty(0)
    jar = Path(jar).resolve(strict=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        model, layers, output = root / "species.lambdas", root / "layers", root / "scores.asc"
        model.write_bytes(fitted)
        shape = _projection_grid(layers, data, predictors)
        _java(["-cp", jar, "density.Project", model, layers, output, "outputformat=cloglog"], root)
        return _read_projection(output, shape, len(data))
