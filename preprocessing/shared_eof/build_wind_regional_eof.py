from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.decomposition import PCA

def parse_n_modes(value: str) -> int | float:
    parsed = float(value)
    if 0.0 < parsed <= 1.0:
        return parsed
    if parsed >= 1.0 and parsed.is_integer():
        return int(parsed)
    raise argparse.ArgumentTypeError("Use an integer mode count, or an EVR target in (0, 1].")


def parse_region(text: str) -> tuple[str, tuple[float, float, float, float]]:
    if ":" not in text:
        raise argparse.ArgumentTypeError(
            f"Region must be name:lon_min,lon_max,lat_min,lat_max; got {text!r}."
        )
    name, bounds_text = text.split(":", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError(f"Region name is empty: {text!r}.")

    parts = [part.strip() for part in bounds_text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"Region bounds must be lon_min,lon_max,lat_min,lat_max; got {text!r}."
        )
    lon_min, lon_max, lat_min, lat_max = (float(part) for part in parts)
    if lat_min > lat_max:
        raise argparse.ArgumentTypeError(f"Invalid latitude order in region: {text!r}.")
    return name, (lon_min, lon_max, lat_min, lat_max)


def parse_regions(values: list[str]) -> dict[str, tuple[float, float, float, float]]:
    regions = dict(parse_region(value) for value in values)
    if not regions:
        raise argparse.ArgumentTypeError("At least one region is required.")
    return regions


# =========================
# 1. IO & data preparation
# =========================

def _extract_date_from_name(name: str) -> pd.Timestamp | None:
    """Extract YYYYMMDD or YYYY_DDD from a filename."""
    m = re.search(r"(\d{8})", name)
    if m is not None:
        return pd.to_datetime(m.group(1), format="%Y%m%d", errors="coerce")

    m = re.search(r"(\d{4})[_-](\d{3})", name)
    if m is None:
        return None

    year = int(m.group(1))
    day_of_year = int(m.group(2))
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=day_of_year - 1)


def _extract_2d_field(arr: np.ndarray, file_name: str) -> np.ndarray:
    arr = np.squeeze(np.asarray(arr, dtype=np.float32))
    if arr.ndim == 2:
        return np.asarray(arr, dtype=np.float32)

    if arr.ndim > 2:
        arr3d = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmean(arr3d, axis=0).astype(np.float32)

    if arr.ndim != 2:
        raise ValueError(
            f"{file_name}: expected a 2D field or singleton-leading dimensions, got {arr.shape}"
        )
    return np.asarray(arr, dtype=np.float32)


def _load_axis_coord(data_path: Path, axis_name: str, expected_size: int) -> np.ndarray | None:
    coord_files = sorted(data_path.rglob(f"{axis_name}.npy"))
    for coord_file in coord_files:
        coord = np.squeeze(np.asarray(np.load(coord_file), dtype=np.float32))
        if coord.ndim == 1 and coord.size == expected_size:
            return coord.astype(np.float32, copy=False)

    parent_coord = data_path.parent / f"{axis_name}.npy"
    if parent_coord.is_file():
        coord = np.squeeze(np.asarray(np.load(parent_coord), dtype=np.float32))
        if coord.ndim == 1 and coord.size == expected_size:
            return coord.astype(np.float32, copy=False)
        coord_files.append(parent_coord)

    if coord_files:
        warnings.warn(
            f"Found {axis_name}.npy near {data_path}, but none matched expected size "
            f"{expected_size}; falling back to linspace."
        )
    return None


def load_ssw_component(
    data_path: str | Path,
    component_name: str,
    start_date: str | None = None,
    freq: str = "D",
    lat_min: float = -15.0,
    lat_max: float = 10.0,
    lon_min: float = 100.0,
    lon_max: float = 140.0,
) -> xr.DataArray:
    """
    Load daily SSW component fields from a directory and return a DataArray
    with dims [time, lat, lon].
    """
    data_path = Path(data_path)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Expected a directory containing daily .npy files: {data_path}")

    aux_npy_stems = {"lat", "lon", "lon_wrapped"}
    all_files = sorted(
        fp for fp in data_path.rglob("*.npy") if fp.stem.lower() not in aux_npy_stems
    )
    if not all_files:
        raise FileNotFoundError(f"No .npy files found in directory: {data_path}")

    dated_files = [(fp, _extract_date_from_name(fp.name)) for fp in all_files]
    if all(t is not None for _, t in dated_files):
        dated_files.sort(key=lambda item: item[1])

    arr_list: list[np.ndarray] = []
    raw_times: list[pd.Timestamp | None] = []

    for fp, inferred_time in dated_files:
        arr_list.append(_extract_2d_field(np.load(fp), fp.name))
        raw_times.append(inferred_time)

    if any(t is None for t in raw_times):
        if start_date is None:
            raise ValueError("Could not infer all dates from filenames; please provide start_date.")
        fallback = pd.date_range(start=start_date, periods=len(dated_files), freq=freq)
        times = [t if t is not None else fallback[i] for i, t in enumerate(raw_times)]
    else:
        times = raw_times

    data = np.stack(arr_list, axis=0)
    _, nlat, nlon = data.shape
    lat = _load_axis_coord(data_path, "lat", nlat)
    lon = _load_axis_coord(data_path, "lon", nlon)
    if lat is None:
        lat = np.linspace(lat_min, lat_max, nlat, dtype=np.float32)
    if lon is None:
        lon = np.linspace(lon_min, lon_max, nlon, dtype=np.float32)

    return xr.DataArray(
        data.astype(np.float32),
        coords={"time": pd.DatetimeIndex(times), "lat": lat, "lon": lon},
        dims=("time", "lat", "lon"),
        name=component_name,
    )


def align_components(components: dict[str, xr.DataArray]) -> dict[str, xr.DataArray]:
    common_time = None
    for da in components.values():
        times = pd.DatetimeIndex(da.time.values)
        common_time = times if common_time is None else common_time.intersection(times)

    if common_time is None or len(common_time) == 0:
        raise ValueError("No common time axis found between SSW components.")

    common_time = common_time.sort_values()
    aligned = {name: da.sel(time=common_time) for name, da in components.items()}

    shapes = {name: da.shape[1:] for name, da in aligned.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"SSW components have different spatial shapes after loading: {shapes}")

    return aligned


# =========================
# 2. Climatology & anomaly
# =========================

def compute_anomaly(
    field: xr.DataArray,
    method: str = "dayofyear",
    smooth_window: int = 15,
    reference_end: str | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    if method not in {"dayofyear", "month"}:
        raise ValueError("method must be 'dayofyear' or 'month'")

    reference = field.sel(time=slice(None, reference_end)) if reference_end else field
    if reference.sizes.get("time", 0) == 0:
        raise ValueError(f"No SSW samples are available on or before reference_end={reference_end}.")

    if method == "dayofyear":
        clim = reference.groupby("time.dayofyear").mean("time", skipna=True)
        if smooth_window > 1:
            clim = clim.rolling(dayofyear=smooth_window, center=True, min_periods=1).mean()
        anomaly = field.groupby("time.dayofyear") - clim
    else:
        clim = reference.groupby("time.month").mean("time", skipna=True)
        if smooth_window > 1:
            clim = clim.rolling(month=min(smooth_window, 3), center=True, min_periods=1).mean()
        anomaly = field.groupby("time.month") - clim

    anomaly.name = f"{field.name}_anomaly"
    clim.name = f"{field.name}_climatology"
    return anomaly.astype(np.float32), clim.astype(np.float32)


# =========================
# 3. Regional EOF
# =========================

def build_valid_space_mask(
    fields: dict[str, xr.DataArray],
    min_valid_fraction: float = 0.95,
    save_path: str | Path | None = None,
) -> xr.DataArray:
    masks = []
    for field in fields.values():
        masks.append((xr.where(np.isfinite(field), 1.0, 0.0).mean("time") >= min_valid_fraction))

    valid_mask = masks[0]
    for mask in masks[1:]:
        valid_mask = valid_mask & mask

    valid_mask = valid_mask.astype(bool)
    valid_mask.name = "valid_space_mask"

    if save_path is not None:
        np.save(save_path, valid_mask.values)

    return valid_mask


def build_region_masks(
    lat: np.ndarray,
    lon: np.ndarray,
    regions: dict[str, tuple[float, float, float, float]],
    valid_mask: xr.DataArray,
    half_open: bool = False,
) -> dict[str, xr.DataArray]:
    masks: dict[str, xr.DataArray] = {}
    lon360 = np.mod(lon.astype(float), 360.0)
    domain_lon_max = float(np.nanmax(lon360))
    domain_lat_max = float(np.nanmax(lat))

    for name, bounds in regions.items():
        lon_min, lon_max, lat_min, lat_max = bounds
        lon_min360 = lon_min % 360.0
        lon_max360 = lon_max % 360.0
        lon_upper_inclusive = not half_open or np.isclose(lon_max360, domain_lon_max)
        lat_upper_inclusive = not half_open or np.isclose(lat_max, domain_lat_max)
        if lon_min360 <= lon_max360:
            lon_upper = lon360 <= lon_max360 if lon_upper_inclusive else lon360 < lon_max360
            lon_mask = (lon360 >= lon_min360) & lon_upper
        else:
            lon_upper = lon360 <= lon_max360 if lon_upper_inclusive else lon360 < lon_max360
            lon_mask = (lon360 >= lon_min360) | lon_upper
        lat_upper = lat <= lat_max if lat_upper_inclusive else lat < lat_max
        lat_mask = (lat >= lat_min) & lat_upper
        mask = (lat_mask[:, None] & lon_mask[None, :]) & valid_mask.values
        if not bool(mask.any()):
            raise ValueError(f"Region {name!r} with bounds {bounds} contains no valid grid points.")
        masks[name] = xr.DataArray(
            mask.astype(bool),
            coords={"lat": valid_mask.lat.values, "lon": valid_mask.lon.values},
            dims=("lat", "lon"),
            name=f"{name}_mask",
        )
    return masks


def _fit_eof(
    Xw: np.ndarray,
    n_modes: int | float,
    max_modes: int | None = None,
) -> PCA:
    max_available = min(Xw.shape[0], Xw.shape[1])
    if max_modes is not None:
        if max_modes < 1:
            raise ValueError("max_modes must be >= 1 when provided.")
        max_available = min(max_available, int(max_modes))
    if max_available < 1:
        raise ValueError("PCA requires at least one valid spatial point.")

    if isinstance(n_modes, (float, np.floating)):
        target_total_evr = float(n_modes)
        if not 0.0 < target_total_evr <= 1.0:
            raise ValueError("Float n_modes must be in (0, 1], e.g. 0.92 for 92% EVR.")

        cache: dict[int, PCA] = {}

        def fit_ncomp(ncomp: int) -> PCA:
            ncomp = min(ncomp, max_available)
            if ncomp not in cache:
                svd_solver = "full" if ncomp == max_available else "randomized"
                eof_model = PCA(n_components=ncomp, svd_solver=svd_solver, random_state=0)
                eof_model.fit(Xw)
                cache[ncomp] = eof_model
            return cache[ncomp]

        fail_ncomp = 0
        high_ncomp = 1
        while high_ncomp < max_available:
            eof_model = fit_ncomp(high_ncomp)
            if float(np.sum(eof_model.explained_variance_ratio_)) >= target_total_evr:
                break
            fail_ncomp = high_ncomp
            high_ncomp = min(max_available, high_ncomp * 2)

        eof_model = fit_ncomp(high_ncomp)
        if float(np.sum(eof_model.explained_variance_ratio_)) < target_total_evr:
            return eof_model

        low = fail_ncomp + 1
        high = high_ncomp
        while low < high:
            mid = (low + high) // 2
            eof_mid = fit_ncomp(mid)
            if float(np.sum(eof_mid.explained_variance_ratio_)) >= target_total_evr:
                high = mid
            else:
                low = mid + 1
        return fit_ncomp(low)

    ncomp = min(int(n_modes), max_available)
    if ncomp < 1:
        raise ValueError("Integer n_modes must be >= 1.")

    svd_solver = "full" if ncomp == max_available else "randomized"
    eof_model = PCA(n_components=ncomp, svd_solver=svd_solver, random_state=0)
    eof_model.fit(Xw)
    return eof_model


def compute_regional_eof(
    anomaly: xr.DataArray,
    region_mask: xr.DataArray,
    n_modes: int | float = 0.92,
    max_modes: int | None = 10,
    area_weighted: bool = True,
    min_valid_fraction: float = 0.95,
    fit_time_mask: np.ndarray | None = None,
) -> dict:
    lat = anomaly.lat.values
    time_index = pd.DatetimeIndex(anomaly.time.values)
    A = anomaly.values
    ntime, nlat, nlon = A.shape
    if fit_time_mask is None:
        fit_time_mask = np.ones(ntime, dtype=bool)
    fit_time_mask = np.asarray(fit_time_mask, dtype=bool)
    if fit_time_mask.shape != (ntime,) or not bool(fit_time_mask.any()):
        raise ValueError("fit_time_mask must select at least one anomaly time step.")

    iy, ix = np.where(region_mask.values)
    if iy.size == 0:
        raise ValueError(f"{anomaly.name}: no valid spatial points found in region mask.")

    X = A[:, iy, ix]
    X_fit = X[fit_time_mask]
    valid_cols = np.mean(np.isfinite(X_fit), axis=0) >= min_valid_fraction
    X = X[:, valid_cols]
    X_fit = X_fit[:, valid_cols]
    iy = iy[valid_cols]
    ix = ix[valid_cols]
    if X.shape[1] == 0:
        raise ValueError(f"{anomaly.name}: no sufficiently complete fit-period grid points remain.")

    col_mean = np.nanmean(X_fit, axis=0)
    bad_fit = np.isnan(X_fit)
    if bad_fit.any():
        X_fit = X_fit.copy()
        X_fit[bad_fit] = np.take(col_mean, np.where(bad_fit)[1])
    bad_all = np.isnan(X)
    if bad_all.any():
        X = X.copy()
        X[bad_all] = np.take(col_mean, np.where(bad_all)[1])

    if area_weighted:
        w = np.sqrt(np.cos(np.deg2rad(lat[iy]))).astype(np.float32)
        w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    else:
        w = np.ones(X.shape[1], dtype=np.float32)

    Xw_fit = X_fit * w[None, :]
    Xw_all = X * w[None, :]
    eof_model = _fit_eof(Xw_fit, n_modes=n_modes, max_modes=max_modes)
    pcs = eof_model.transform(Xw_all).astype(np.float32)
    ncomp = pcs.shape[1]
    eofs = eof_model.components_.astype(np.float32) / w[None, :]

    for k in range(ncomp):
        jmax = int(np.argmax(np.abs(eofs[k])))
        if eofs[k, jmax] < 0:
            eofs[k] *= -1.0
            pcs[:, k] *= -1.0

    evr = eof_model.explained_variance_ratio_.astype(np.float32)
    return {
        "pcs": pcs,
        "eofs": eofs,
        "iy": iy,
        "ix": ix,
        "weights": w,
        "mean_weighted": eof_model.mean_.astype(np.float32),
        "fill_mean": col_mean.astype(np.float32),
        "explained_variance_ratio": evr,
        "n_points": int(region_mask.values.sum()),
        "used_points": int(X.shape[1]),
        "selected_n_modes": ncomp,
        "time": time_index,
    }


def build_ml_features(eof_results: dict[str, dict]) -> tuple[pd.DataFrame, list[str]]:
    names = list(eof_results)
    if not names:
        raise ValueError("No EOF results found.")

    time_index = eof_results[names[0]]["time"]
    blocks = []
    feature_names = []

    for name in names:
        pcs = eof_results[name]["pcs"]
        blocks.append(pcs)
        for j in range(pcs.shape[1]):
            feature_names.append(f"{name}_pc{j + 1}")

    X = np.concatenate(blocks, axis=1).astype(np.float32)
    feature_df = pd.DataFrame(X, index=time_index, columns=feature_names)
    return feature_df, feature_names


# =========================
# 5. End-to-end pipeline
# =========================

def run_pipeline(
    taux_path: str | Path,
    tauy_path: str | Path,
    output_dir: str | Path,
    start_date: str | None = None,
    freq: str = "D",
    lat_min: float = -15.0,
    lat_max: float = 10.0,
    lon_min: float = 100.0,
    lon_max: float = 140.0,
    n_modes: int | float = 0.92,
    max_modes: int | None = 10,
    anomaly_method: str = "dayofyear",
    clim_smooth_window: int = 15,
    min_valid_fraction: float = 0.95,
    regions: dict[str, tuple[float, float, float, float]] | None = None,
    fit_end_date: str = "2019-12-31",
    half_open_regions: bool = False,
) -> tuple[dict[str, xr.DataArray], dict[str, xr.DataArray], dict[str, xr.DataArray], dict[str, dict], pd.DataFrame]:
    """
    End-to-end SSW taux/tauy -> climatology -> anomaly -> regional EOF -> ML features.
    """
    if regions is None:
        regions = parse_regions(
            [
                "wpac:130,140,-5,10",
                "indo:115,130,-10,5",
                "eindian:100,115,-15,-5",
            ]
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading SSW components...")
    components = {
        "taux": load_ssw_component(
            taux_path,
            "taux",
            start_date=start_date,
            freq=freq,
            lat_min=lat_min,
            lat_max=lat_max,
            lon_min=lon_min,
            lon_max=lon_max,
        ),
        "tauy": load_ssw_component(
            tauy_path,
            "tauy",
            start_date=start_date,
            freq=freq,
            lat_min=lat_min,
            lat_max=lat_max,
            lon_min=lon_min,
            lon_max=lon_max,
        ),
    }
    components = align_components(components)
    fit_time_mask = np.asarray(
        next(iter(components.values())).time.values <= np.datetime64(fit_end_date),
        dtype=bool,
    )
    if not bool(fit_time_mask.any()):
        raise ValueError(f"No SSW samples are available on or before fit_end_date={fit_end_date}.")
    fit_components = {
        name: field.isel(time=fit_time_mask)
        for name, field in components.items()
    }

    print("Building valid spatial mask...")
    valid_mask = build_valid_space_mask(fit_components, min_valid_fraction=min_valid_fraction)
    first_component = next(iter(components.values()))
    region_masks = build_region_masks(
        lat=first_component.lat.values,
        lon=first_component.lon.values,
        regions=regions,
        valid_mask=valid_mask,
        half_open=half_open_regions,
    )

    print("Computing SSW anomalies...")
    anomalies: dict[str, xr.DataArray] = {}
    climatologies: dict[str, xr.DataArray] = {}
    for name, field in components.items():
        anomaly, climatology = compute_anomaly(
            field,
            method=anomaly_method,
            smooth_window=clim_smooth_window,
            reference_end=fit_end_date,
        )
        anomalies[name] = anomaly
        climatologies[name] = climatology

    print("Computing regional EOF...")
    eof_results: dict[str, dict] = {}
    for component_name, anomaly in anomalies.items():
        for region_name, region_mask in region_masks.items():
            feature_name = f"{component_name}_{region_name}"
            eof_results[feature_name] = compute_regional_eof(
                anomaly,
                region_mask=region_mask,
                n_modes=n_modes,
                max_modes=max_modes,
                area_weighted=True,
                min_valid_fraction=min_valid_fraction,
                fit_time_mask=fit_time_mask,
            )

    print("Building ML feature matrix...")
    ml_features_df, ml_feature_names = build_ml_features(eof_results)
    ml_features_df.to_csv(output_dir / "SSW_EOF_features_100E-140E_15S-10N.csv")
    np.save(output_dir / "SSW_EOF_features_100E-140E_15S-10N.npy", ml_features_df.values.astype(np.float32))
    first_component = next(iter(components.values()))
    fit_metadata = {
        "fit_start": str(pd.Timestamp(first_component.time.values[fit_time_mask][0]).date()),
        "fit_end": fit_end_date,
        "transform_start": str(pd.Timestamp(first_component.time.values[0]).date()),
        "transform_end": str(pd.Timestamp(first_component.time.values[-1]).date()),
        "n_modes": n_modes,
        "max_modes": max_modes,
        "anomaly_reference": "fit period only",
        "valid_mask_reference": "fit period only",
        "pca_reference": "fit period only",
        "region_bounds": regions,
        "region_boundary_convention": "lower-inclusive, upper-exclusive except domain maximum" if half_open_regions else "closed",
        "feature_names": ml_feature_names,
        "regions": {
            name: {
                "selected_n_modes": int(result["selected_n_modes"]),
                "n_points": int(result["n_points"]),
                "used_points": int(result["used_points"]),
                "explained_variance_ratio": [
                    float(value) for value in result["explained_variance_ratio"]
                ],
            }
            for name, result in eof_results.items()
        },
    }
    (output_dir / "SSW_EOF_fit_metadata.json").write_text(
        json.dumps(fit_metadata, indent=2),
        encoding="utf-8",
    )

    print("Done.")
    print(f"Final ML feature shape: {ml_features_df.shape}")
    print(f"Final feature names: {ml_feature_names}")

    return components, anomalies, climatologies, eof_results, ml_features_df


# =========================
# 6. Minimal runnable example
# =========================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build regional wind stress EOF features.")
    parser.add_argument(
        "--taux-path",
        default="/mnt/e/Data/ITF/SSW/cropped_100E-140E_15S-10N/taux",
        help="Input cropped taux .npy directory.",
    )
    parser.add_argument(
        "--tauy-path",
        default="/mnt/e/Data/ITF/SSW/cropped_100E-140E_15S-10N/tauy",
        help="Input cropped tauy .npy directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/e/Data/ITF/SSW/SSW_region_features",
        help="Output directory for EOF feature CSV/NPY.",
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        default=[
            "wpac:130,140,-5,10",
            "indo:115,130,-10,5",
            "eindian:100,115,-15,-5",
        ],
        help="Region list: name:lon_min,lon_max,lat_min,lat_max.",
    )
    parser.add_argument(
        "--half-open-regions",
        action="store_true",
        help="Treat upper bounds as exclusive, except bounds at the domain maximum.",
    )
    parser.add_argument("--lat-min", type=float, default=-15.0)
    parser.add_argument("--lat-max", type=float, default=10.0)
    parser.add_argument("--lon-min", type=float, default=100.0)
    parser.add_argument("--lon-max", type=float, default=140.0)
    parser.add_argument("--start-date", default="1993-01-01", help="Fallback start date if filenames lack dates.")
    parser.add_argument(
        "--fit-end-date",
        default="2019-12-31",
        help="Last date used to estimate climatology, valid mask, and EOF bases.",
    )
    parser.add_argument("--freq", default="D", help="Fallback pandas frequency if filenames lack dates.")
    parser.add_argument("--n-modes", type=parse_n_modes, default=0.92, help="Integer mode count or EVR target in (0, 1].")
    parser.add_argument("--max-modes", type=int, default=10, help="Maximum EOF modes. Use <=0 for no cap.")
    parser.add_argument("--anomaly-method", choices=["dayofyear", "month"], default="dayofyear")
    parser.add_argument("--clim-smooth-window", type=int, default=15)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_modes = None if args.max_modes <= 0 else args.max_modes
    regions = parse_regions(args.regions)

    components, anomalies, climatologies, eof_results, ml_features_df = run_pipeline(
        taux_path=args.taux_path,
        tauy_path=args.tauy_path,
        output_dir=args.output_dir,
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
        start_date=args.start_date,
        freq=args.freq,
        n_modes=args.n_modes,
        max_modes=max_modes,
        anomaly_method=args.anomaly_method,
        clim_smooth_window=args.clim_smooth_window,
        min_valid_fraction=args.min_valid_fraction,
        regions=regions,
        fit_end_date=args.fit_end_date,
        half_open_regions=args.half_open_regions,
    )

    print({name: da.shape for name, da in components.items()})
    print(ml_features_df.head())


if __name__ == "__main__":
    main()
