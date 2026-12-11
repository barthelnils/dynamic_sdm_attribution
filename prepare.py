"""Convert aligned 1 km environmental rasters and cleaned occurrence records to analysis tables."""
import argparse
import csv
import gzip
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

YEARS = range(2007, 2025)
STATIC = {
    "soil": "soil_ka5_prop_1km_fin.tif",
    "bodenart": "bodenart_1km_fin.tif",
    "dem": "DEM_1km_fin.tif",
    "forest_dist": "dist_forest_edge_2018_1km_fin.tif",
    "road_dist": "dist_major_street_1km_fin.tif",
    "water_dist": "dist_standing_water_1km_fin.tif",
    "nitrogen": "n_deposition_mean_1km_fin.tif",
}
SOIL_CLASSES = {1: "extraction_areas", 2: "water_bodies", 3: "loamy_sands", 4: "loamy_silts",
                5: "peatlands", 7: "pure_sands", 8: "sandy_loams", 10: "silty_clays",
                11: "settlement", 12: "clayey_loams", 13: "clayey_silts", 14: "tidal_flats"}


def aligned(path, ref):
    from osgeo import gdal

    ds = gdal.Open(str(path))
    if ((ds.RasterXSize, ds.RasterYSize) != (ref.RasterXSize, ref.RasterYSize)
            or not np.allclose(ds.GetGeoTransform(), ref.GetGeoTransform(), rtol=0, atol=1e-6)
            or not ds.GetSpatialRef().IsSame(ref.GetSpatialRef())):
        raise ValueError(f"{path} does not match the reference grid.")
    return ds

def values(band):
    data = band.ReadAsArray().astype(np.float32)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        data[data == nodata] = np.nan
    data[~np.isfinite(data)] = np.nan
    return data

def rasterize_vector(path, ref, block_layer):
    from osgeo import gdal, ogr, osr

    source = ogr.Open(str(path))
    layer = source.GetLayer()
    target = ref.GetSpatialRef()
    source_crs = layer.GetSpatialRef()
    if source_crs is None:
        raise ValueError(f"Missing coordinate reference system in {path}.")
    for crs in (source_crs, target):
        crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(source_crs, target)
    projected = ogr.GetDriverByName("Memory").CreateDataSource("")
    shapes = projected.CreateLayer("areas", target)
    fields = ("block", "fold") if block_layer else ("inside",)
    for field in fields:
        shapes.CreateField(ogr.FieldDefn(field, ogr.OFTInteger))
    block_codes, folds = {}, {}
    for original in layer:
        geometry = original.GetGeometryRef()
        if geometry is None or geometry.IsEmpty():
            continue
        shape = geometry.Clone()
        if not shape.IsValid():
            raise ValueError(f"Invalid polygon in {path} (feature {original.GetFID()}).")
        shape.Transform(transform)
        feature = ogr.Feature(shapes.GetLayerDefn())
        feature.SetGeometry(shape)
        if block_layer:
            key, fold = original.GetField("block_id"), original.GetField("cv_fold")
            if key is None or fold not in (1, 2, 3, 4, 5) or folds.setdefault(key, fold) != fold:
                raise ValueError("Supply one cv_fold (1–5) for each block_id.")
            feature.SetField("block", block_codes.setdefault(key, len(block_codes) + 1))
            feature.SetField("fold", int(fold))
        else:
            feature.SetField("inside", 1)
        shapes.CreateFeature(feature)
    if not shapes.GetFeatureCount():
        raise ValueError(f"No polygon geometries in {path}.")
    raster = gdal.GetDriverByName("MEM").Create("", ref.RasterXSize, ref.RasterYSize, len(fields), gdal.GDT_Int32)
    raster.SetGeoTransform(ref.GetGeoTransform())
    raster.SetProjection(ref.GetProjection())
    arrays = []
    for i, field in enumerate(fields, 1):
        shapes.ResetReading()
        gdal.RasterizeLayer(raster, [i], shapes, options=[f"ATTRIBUTE={field}", "ALL_TOUCHED=FALSE"])
        arrays.append(raster.GetRasterBand(i).ReadAsArray())
    return arrays


def write_grid(env, ref, rows, cols, dest):
    landsat = aligned(env / "Landsat_AnnualMedians_2007_2024_1km_fin.tif", ref)
    bands = {year: {} for year in YEARS}
    for i in range(1, landsat.RasterCount + 1):
        label = landsat.GetRasterBand(i).GetDescription()
        parsed = re.fullmatch(r"(.+?)_(\d{4})", label)
        if parsed and int(parsed[2]) in YEARS and "_ALL" not in label:
            name = "landsat_" + parsed[1]
            year_bands = bands[int(parsed[2])]
            if name in year_bands:
                raise ValueError(f"Duplicate Landsat band {label}.")
            year_bands[name] = i
    static = {}
    for key, filename in STATIC.items():
        ds = aligned(env / filename, ref)
        if key == "bodenart":
            if ds.RasterCount != 1:
                raise ValueError("Bodenart must contain one categorical band.")
            raw = values(ds.GetRasterBand(1))[rows, cols]
            for code, label in SOIL_CLASSES.items():
                static[f"bodenart_class_{code}_{label}"] = np.where(np.isfinite(raw), np.rint(raw) == code, np.nan)
        else:
            for i in range(1, ds.RasterCount + 1):
                band = ds.GetRasterBand(i)
                name = f"{key}_{band.GetDescription() or f'band{i}'}"
                if name in static:
                    raise ValueError(f"Duplicate static band {name}.")
                static[name] = values(band)[rows, cols]

    names = None
    with gzip.open(dest / "annual_grid.csv.gz", "wt", encoding="utf-8", newline="") as out:
        for year in YEARS:
            arrays = {name: values(landsat.GetRasterBand(i))[rows, cols] for name, i in bands[year].items()}
            ds = aligned(env / f"climate_{year}_fin.tif", ref)
            for i in range(1, ds.RasterCount + 1):
                band = ds.GetRasterBand(i)
                name = f"climate_{band.GetDescription() or f'band{i}'}"
                if "trend5" in name.lower() or "sd5" in name.lower():
                    continue
                if name in arrays:
                    raise ValueError(f"Duplicate climate band {name}.")
                arrays[name] = values(band)[rows, cols]
            arrays.update(static)
            if not bands[year]:
                raise ValueError(f"Missing annual Landsat bands for {year}.")
            if names is None:
                names = list(arrays)
                csv.writer(out).writerow(["year", "row", "col", *names])
            if set(names) != set(arrays):
                raise ValueError(f"Predictor names differ in {year}.")
            matrix = np.column_stack([np.full(len(rows), year), rows, cols, *[arrays[p] for p in names]])
            np.savetxt(out, matrix, delimiter=",", fmt=["%d"] * 3 + ["%.9g"] * len(names))


def write_records(source, output, ref, mask, focal):
    from osgeo import osr

    paths = sorted(source.rglob("*_occurrence_clean.csv")) if source.is_dir() else [source]
    if not paths or (source.is_dir() and not focal):
        raise ValueError(f"Supply cleaned occurrence CSVs or one target-group CSV: {source}")
    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    target = ref.GetSpatialRef()
    for crs in (wgs84, target):
        crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(wgs84, target)
    x0, dx, _, y0, _, dy = ref.GetGeoTransform()
    keys = set()
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((["species"] if focal else []) + ["year", "row", "col"])
        for path in paths:
            with path.open(encoding="utf-8-sig", newline="") as records:
                reader = csv.DictReader(records)
                fields = {k.lower(): k for k in reader.fieldnames or []}
                def column(*names):
                    return next((fields[k] for k in names if k in fields), None)
                lon, lat, year_col = column("longitude", "lon", "x"), column("latitude", "lat", "y"), column("year")
                if not all((lon, lat, year_col)):
                    raise ValueError(f"Missing longitude, latitude or year in {path}.")
                species_col = column("species")
                if focal and not species_col and not source.is_dir():
                    raise ValueError("The combined occurrence CSV needs a species column.")
                default_species = " ".join(path.stem.split("_")[:2])
                for record in reader:
                    year = float(record[year_col])
                    if not year.is_integer() or int(year) not in YEARS:
                        continue
                    x, y, _ = transform.TransformPoint(float(record[lon]), float(record[lat]))
                    row, col = int(np.floor((y-y0)/dy)), int(np.floor((x-x0)/dx))
                    if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1] and mask[row, col]):
                        continue
                    species = record[species_col].strip() if species_col else default_species
                    key = ((species,) if focal else ()) + (int(year), row, col)
                    if key not in keys:
                        writer.writerow(key)
                        keys.add(key)
    if not keys:
        raise ValueError(f"No records from {source} fall in the study grid during 2007–2024.")
    print(f"{output.name}: {len(keys):,} unique records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("env", "occurrences", "target-group", "blocks", "natura", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    from osgeo import gdal, ogr
    gdal.UseExceptions()
    ogr.UseExceptions()
    from osgeo import osr
    osr.UseExceptions()
    ref = gdal.Open(str(args.env / STATIC["dem"]))
    x0, dx, rx, y0, ry, dy = ref.GetGeoTransform()
    if not np.allclose([dx, rx, ry, dy], [1000, 0, 0, -1000]) or not np.isclose(ref.GetSpatialRef().GetLinearUnits(), 1):
        raise ValueError("Expected north-up 1 km grid cells in a projected metre-based CRS.")
    blocks, folds = rasterize_vector(args.blocks, ref, True)
    inside, = rasterize_vector(args.natura, ref, False)
    dem_valid = np.isfinite(values(ref.GetRasterBand(1)))
    mask = dem_valid & (blocks > 0)
    if not mask.any() or not inside[mask].any() or inside[mask].all():
        raise ValueError("Check overlap of the study grid, spatial blocks and Natura 2000 polygons.")
    print(f"Study grid: {mask.sum():,} cells. Finite DEM cells outside the spatial blocks: {(dem_valid & ~mask).sum():,}.")
    rows, cols = np.nonzero(mask)
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        dest = Path(tmp)
        with (dest / "cells.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["row", "col", "x", "y", "fold", "block_id", "inside"])
            columns = (rows, cols, x0 + (cols+.5)*dx, y0 + (rows+.5)*dy,
                       folds[mask], blocks[mask], inside[mask])
            if len({len(column) for column in columns}) != 1:
                raise ValueError("Cell table columns must have equal lengths.")
            writer.writerows(zip(*columns))
        write_grid(args.env, ref, rows, cols, dest)
        write_records(args.occurrences, dest / "occurrences.csv", ref, mask, True)
        write_records(args.target_group, dest / "target_group.csv", ref, mask, False)
        for file in dest.iterdir():
            file.replace(args.out / file.name)


if __name__ == "__main__":
    main()
