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

DEFAULT_DATA_PATH = Path("/mnt/e/Data/ITF/SSH/SSH_glory_cropped_100E-140E_15S-10N")
DEFAULT_REGION_MAP_PATH = Path("/mnt/e/Data/ITF/SSH/SSH_seed_graph_partition_100E-140E_15S-10N/final_region_map.npy")
DEFAULT_OUTPUT_DIR = Path("/mnt/e/Data/ITF/SSH/SSH_region_features")
AUX_NPY_STEMS = {"lat", "lon", "lon_wrapped"}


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
    """Extract YYYYMMDD from a filename."""
    m = re.search(r"(\d{8})", name)
    if m is None:
        return None
    return pd.to_datetime(m.group(1), format="%Y%m%d", errors="coerce")


def _load_axis_coord(data_path: Path, axis_name: str, expected_size: int) -> np.ndarray | None:
    coord_path = data_path / f"{axis_name}.npy"
    if not coord_path.is_file():
        return None

    coord = np.squeeze(np.asarray(np.load(coord_path), dtype=np.float32))
    if coord.ndim != 1 or coord.size != expected_size:
        warnings.warn(
            f"{coord_path} does not match expected size {expected_size}; falling back to linspace."
        )
        return None
    return coord.astype(np.float32, copy=False)



def load_ssh_data(
    data_path: str | Path,
    start_date: str | None = None,
    freq: str = "D",
    lat_min: float = -15.0,
    lat_max: float = 10.0,
    lon_min: float = 100.0,
    lon_max: float = 140.0,
) -> xr.DataArray:
    """
    Load daily SSH fields from a directory and return xarray.DataArray
    with dims [time, lat, lon].
    """
    data_path = Path(data_path)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Expected a directory containing daily .npy files: {data_path}")

    all_files = sorted(
        fp for fp in data_path.rglob("*.npy") if fp.stem.lower() not in AUX_NPY_STEMS
    )
    if not all_files:
        raise FileNotFoundError(f"No .npy files found in directory: {data_path}")

    arr_list: list[np.ndarray] = []
    raw_times: list[pd.Timestamp | None] = []

    for fp in all_files:
        arr = np.load(fp)
        arr2d = np.squeeze(arr).astype(np.float32)
        if arr2d.ndim != 2:
            raise ValueError(f"{fp.name}: expected arr[0, 0] to be 2D, got {arr2d.shape}")
        arr_list.append(np.asarray(arr2d, dtype=np.float32))
        raw_times.append(_extract_date_from_name(fp.name))

    if any(t is None for t in raw_times):
        if start_date is None:
            raise ValueError("Could not infer all dates from filenames; please provide start_date.")
        fallback = pd.date_range(start=start_date, periods=len(all_files), freq=freq)
        times = [t if t is not None else fallback[i] for i, t in enumerate(raw_times)]
    else:
        times = raw_times

    data = np.stack(arr_list, axis=0)  # [time, lat, lon]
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
        name="ssh",
    )



def build_ocean_mask(
    ssh: xr.DataArray,
    min_valid_fraction: float = 0.95,
    save_path: str | Path | None = None,
) -> xr.DataArray:
    valid_fraction = xr.where(np.isfinite(ssh), 1.0, 0.0).mean(dim="time")
    ocean_mask = (valid_fraction >= min_valid_fraction).astype(bool)
    ocean_mask.name = "ocean_mask"

    if save_path is not None:
        np.save(save_path, ocean_mask.values)

    return ocean_mask



def load_existing_region_map(
    region_map_path: str | Path,
    ocean_mask: np.ndarray,
    flipud: bool = False,
) -> np.ndarray:
    """
    Load an existing 2D region map from .npy or an Excel ``region_map`` sheet.

    Requirements:
    - shape must match ocean_mask
    - labels > 0 are treated as valid regions
    - 0 is treated as background / unassigned points
    - NaN / negative values are treated as unassigned and set to 0
    - non-ocean points are forced to 0
    """
    region_map_path = Path(region_map_path)
    if not region_map_path.is_file():
        raise FileNotFoundError(f"Region map not found: {region_map_path}")

    if region_map_path.suffix.lower() == ".npy":
        arr = np.load(region_map_path)
    elif region_map_path.suffix.lower() in {".xlsx", ".xlsm"}:
        arr = pd.read_excel(
            region_map_path,
            sheet_name="region_map",
            header=None,
        ).to_numpy()
    else:
        raise ValueError(
            f"Unsupported region map format {region_map_path.suffix!r}; use .npy or .xlsx."
        )

    arr = np.asarray(arr)
    if flipud:
        arr = np.flipud(arr)
    if arr.shape != ocean_mask.shape:
        raise ValueError(
            f"Region map shape {arr.shape} does not match ocean mask shape {ocean_mask.shape}"
        )

    if np.issubdtype(arr.dtype, np.floating):
        arr = np.where(np.isfinite(arr), arr, -1)

    label_map = arr.astype(np.int32, copy=False)
    label_map[label_map < 0] = 0
    label_map[~ocean_mask] = 0

    valid_labels = sorted(int(x) for x in np.unique(label_map) if x > 0)
    if not valid_labels:
        raise ValueError("No valid region labels found in existing region map.")

    return label_map


def build_label_map_from_regions(
    lat: np.ndarray,
    lon: np.ndarray,
    ocean_mask: np.ndarray,
    regions: dict[str, tuple[float, float, float, float]],
) -> np.ndarray:
    label_map = np.zeros(ocean_mask.shape, dtype=np.int32)
    lon360 = np.mod(lon.astype(float), 360.0)

    for label, (name, bounds) in enumerate(regions.items(), start=1):
        lon_min, lon_max, lat_min, lat_max = bounds
        lon_min360 = lon_min % 360.0
        lon_max360 = lon_max % 360.0
        if lon_min360 <= lon_max360:
            lon_mask = (lon360 >= lon_min360) & (lon360 <= lon_max360)
        else:
            lon_mask = (lon360 >= lon_min360) | (lon360 <= lon_max360)
        lat_mask = (lat >= lat_min) & (lat <= lat_max)
        mask = (lat_mask[:, None] & lon_mask[None, :]) & ocean_mask & (label_map == 0)
        if not bool(mask.any()):
            raise ValueError(f"Region {name!r} with bounds {bounds} contains no valid grid points.")
        label_map[mask] = label

    return label_map


# =========================
# 2. SSH anomaly & features
# =========================

def compute_ssh_anomaly(
    ssh: xr.DataArray,
    method: str = "dayofyear",
    smooth_window: int = 15,
    reference_end: str | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    if method not in {"dayofyear", "month"}:
        raise ValueError("method must be 'dayofyear' or 'month'")

    reference = ssh.sel(time=slice(None, reference_end)) if reference_end else ssh
    if reference.sizes.get("time", 0) == 0:
        raise ValueError(f"No SSH samples are available on or before reference_end={reference_end}.")

    if method == "dayofyear":
        clim = reference.groupby("time.dayofyear").mean("time", skipna=True)
        if smooth_window > 1:
            clim = clim.rolling(dayofyear=smooth_window, center=True, min_periods=1).mean()
        anomaly = ssh.groupby("time.dayofyear") - clim
    else:
        clim = reference.groupby("time.month").mean("time", skipna=True)
        if smooth_window > 1:
            clim = clim.rolling(month=min(smooth_window, 3), center=True, min_periods=1).mean()
        anomaly = ssh.groupby("time.month") - clim

    anomaly.name = "ssh_anomaly"
    clim.name = "ssh_climatology"
    return anomaly.astype(np.float32), clim.astype(np.float32)



def _lag1_autocorr_matrix(x: np.ndarray) -> np.ndarray:
    x0 = x[:-1]
    x1 = x[1:]
    m = np.isfinite(x0) & np.isfinite(x1)
    ac1 = np.full(x.shape[1], np.nan, dtype=np.float32)

    for j in range(x.shape[1]):
        mj = m[:, j]
        if mj.sum() < 3:
            continue
        a = x0[mj, j]
        b = x1[mj, j]
        a = a - a.mean()
        b = b - b.mean()
        denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
        if denom > 0:
            ac1[j] = np.sum(a * b) / denom
    return ac1



def _harmonic_amplitudes(climatology_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = climatology_values.shape[0]
    t = np.arange(n, dtype=np.float64)

    cos1 = np.cos(2.0 * np.pi * t / n)[:, None]
    sin1 = np.sin(2.0 * np.pi * t / n)[:, None]
    cos2 = np.cos(4.0 * np.pi * t / n)[:, None]
    sin2 = np.sin(4.0 * np.pi * t / n)[:, None]

    y = climatology_values.astype(np.float64)

    a1 = (2.0 / n) * np.nansum(y * cos1, axis=0)
    b1 = (2.0 / n) * np.nansum(y * sin1, axis=0)
    a2 = (2.0 / n) * np.nansum(y * cos2, axis=0)
    b2 = (2.0 / n) * np.nansum(y * sin2, axis=0)

    annual_amp = np.sqrt(a1**2 + b1**2).astype(np.float32)
    semiannual_amp = np.sqrt(a2**2 + b2**2).astype(np.float32)
    return annual_amp, semiannual_amp



def _compute_gradient_magnitude(field_2d: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    filled = field_2d.copy()
    if np.isnan(filled).all():
        return np.full_like(filled, np.nan, dtype=np.float32)

    fill_value = np.nanmedian(filled)
    filled = np.where(np.isfinite(filled), filled, fill_value)
    dfdlat, dfdlon = np.gradient(filled, lat, lon, edge_order=1)
    return np.sqrt(dfdlat**2 + dfdlon**2).astype(np.float32)



def extract_grid_features(
    ssh: xr.DataArray,
    anomaly: xr.DataArray,
    climatology: xr.DataArray,
    ocean_mask: xr.DataArray,
) -> tuple[pd.DataFrame, list[str]]:
    mask = ocean_mask.values
    lat_idx, lon_idx = np.where(mask)

    mean_ssh = ssh.mean("time", skipna=True).values
    std_ssh = ssh.std("time", skipna=True).values
    anomaly_var = anomaly.var("time", skipna=True).values

    if "dayofyear" in climatology.dims:
        seasonal_amp = (climatology.max("dayofyear") - climatology.min("dayofyear")).values
        clim_vals = climatology.values
    elif "month" in climatology.dims:
        seasonal_amp = (climatology.max("month") - climatology.min("month")).values
        clim_vals = climatology.values
    else:
        raise ValueError("Unexpected climatology dimension.")

    clim_ocean = clim_vals[:, lat_idx, lon_idx]
    annual_amp, semiannual_amp = _harmonic_amplitudes(clim_ocean)

    anomaly_ocean = anomaly.values[:, lat_idx, lon_idx]
    lag1 = _lag1_autocorr_matrix(anomaly_ocean)

    grad_mag = _compute_gradient_magnitude(mean_ssh, ssh.lat.values, ssh.lon.values)
    lon2d, lat2d = np.meshgrid(ssh.lon.values, ssh.lat.values)

    feature_dict: dict[str, np.ndarray] = {
        "mean_ssh": mean_ssh[lat_idx, lon_idx],
        "std_ssh": std_ssh[lat_idx, lon_idx],
        "seasonal_amp": seasonal_amp[lat_idx, lon_idx],
        "anomaly_var": anomaly_var[lat_idx, lon_idx],
        "lag1_autocorr": lag1,
        "annual_amp": annual_amp,
        "semiannual_amp": semiannual_amp,
        "grad_mag": grad_mag[lat_idx, lon_idx],
        "lat": lat2d[lat_idx, lon_idx].astype(np.float32),
        "lon": lon2d[lat_idx, lon_idx].astype(np.float32),
    }

    feature_names = list(feature_dict.keys())
    feature_df = pd.DataFrame({name: feature_dict[name] for name in feature_names})
    return feature_df, feature_names


# =========================
# 3. Regional EOF
# =========================

def _fit_region_eof(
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
        raise ValueError("Region EOF requires at least one valid spatial point.")

    if isinstance(n_modes, (float, np.floating)):
        target_total_evr = float(n_modes)
        if not 0.0 < target_total_evr <= 1.0:
            raise ValueError("Float n_modes must be in (0, 1], e.g. 0.95 for 95% EVR.")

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

    ncomp = int(n_modes)
    if ncomp < 1:
        raise ValueError("Integer n_modes must be >= 1.")

    ncomp = min(ncomp, max_available)
    svd_solver = "full" if ncomp == max_available else "randomized"
    eof_model = PCA(n_components=ncomp, svd_solver=svd_solver, random_state=0)
    eof_model.fit(Xw)
    return eof_model


def compute_regional_eof(
    anomaly: xr.DataArray,
    label_map: np.ndarray,
    n_modes: int | float = 2,
    max_modes: int | None = None,
    min_points: int = 50,
    min_valid_fraction: float = 0.95,
    area_weighted: bool = True,
    fit_time_mask: np.ndarray | None = None,
) -> dict[int, dict]:
    results: dict[int, dict] = {}

    lat = anomaly.lat.values
    time_index = pd.DatetimeIndex(anomaly.time.values)
    A = anomaly.values
    ntime, nlat, nlon = A.shape
    if fit_time_mask is None:
        fit_time_mask = np.ones(ntime, dtype=bool)
    fit_time_mask = np.asarray(fit_time_mask, dtype=bool)
    if fit_time_mask.shape != (ntime,) or not bool(fit_time_mask.any()):
        raise ValueError("fit_time_mask must select at least one anomaly time step.")

    labels = sorted(int(x) for x in np.unique(label_map) if x > 0)

    for lab in labels:
        region_mask = label_map == lab
        n_points_raw = int(region_mask.sum())

        if n_points_raw < min_points:
            warnings.warn(f"Cluster {lab} has only {n_points_raw} points; output may be weak.")

        iy, ix = np.where(region_mask)
        X = A[:, iy, ix]
        X_fit = X[fit_time_mask]

        valid_cols = np.mean(np.isfinite(X_fit), axis=0) >= min_valid_fraction
        X = X[:, valid_cols]
        X_fit = X_fit[:, valid_cols]
        iy = iy[valid_cols]
        ix = ix[valid_cols]
        used_points = X.shape[1]
        if used_points == 0:
            results[lab] = {
                "pcs": np.zeros((ntime, 0), dtype=np.float32),
                "explained_variance_ratio": np.zeros(0, dtype=np.float32),
                "n_points": n_points_raw,
                "used_points": used_points,
                "selected_n_modes": 0,
                "time": time_index,
            }
            continue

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
            w = np.ones(used_points, dtype=np.float32)

        Xw_fit = X_fit * w[None, :]
        Xw_all = X * w[None, :]
        eof_model = _fit_region_eof(Xw_fit, n_modes=n_modes, max_modes=max_modes)
        pcs = eof_model.transform(Xw_all).astype(np.float32)
        ncomp = pcs.shape[1]
        eofs_weighted = eof_model.components_.astype(np.float32)
        eofs = eofs_weighted / w[None, :]
        evr = eof_model.explained_variance_ratio_.astype(np.float32)

        if isinstance(n_modes, (float, np.floating)):
            target_total_evr = float(n_modes)
            if float(evr.sum()) + 1e-8 < target_total_evr:
                warnings.warn(
                    f"Cluster {lab} reached only {float(evr.sum()):.2%} EVR; "
                    f"target was {target_total_evr:.2%}."
                )
        elif ncomp < int(n_modes):
            warnings.warn(
                f"Cluster {lab} supports only {ncomp} modes after filtering; "
                f"requested {int(n_modes)}."
            )

        for k in range(ncomp):
            jmax = int(np.argmax(np.abs(eofs[k])))
            if eofs[k, jmax] < 0:
                eofs[k] *= -1.0
                pcs[:, k] *= -1.0

        results[lab] = {
            "pcs": pcs,
            "explained_variance_ratio": evr,
            "n_points": n_points_raw,
            "used_points": used_points,
            "selected_n_modes": ncomp,
            "time": time_index,
        }

    return results



def build_ml_features(
    regional_eof_results: dict[int, dict],
) -> tuple[pd.DataFrame, list[str]]:
    labels = sorted(regional_eof_results.keys())
    if not labels:
        raise ValueError("No regional EOF results found.")

    time_index = regional_eof_results[labels[0]]["time"]
    blocks = []
    feature_names = []

    for lab in labels:
        pcs = regional_eof_results[lab]["pcs"]
        blocks.append(pcs)
        for j in range(pcs.shape[1]):
            feature_names.append(f"cluster_{lab}_pc{j + 1}")

    X = np.concatenate(blocks, axis=1).astype(np.float32) if blocks else np.empty((len(time_index), 0), dtype=np.float32)
    feature_df = pd.DataFrame(X, index=time_index, columns=feature_names)
    return feature_df, feature_names


# =========================
# 5. End-to-end pipeline
# =========================

def run_pipeline(
    data_path: str | Path,
    region_map_path: str | Path,
    output_dir: str | Path,
    start_date: str | None = None,
    freq: str = "D",
    lat_min: float = -15.0,
    lat_max: float = 10.0,
    lon_min: float = 100.0,
    lon_max: float = 140.0,
    n_modes: int | float = 5,
    max_modes: int | None = None,
    anomaly_method: str = "dayofyear",
    clim_smooth_window: int = 15,
    min_valid_fraction: float = 0.95,
    min_points_for_eof: int = 50,
    region_source: str = "map",
    regions: dict[str, tuple[float, float, float, float]] | None = None,
    fit_end_date: str = "2019-12-31",
    region_map_flipud: bool = False,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, dict[int, dict], pd.DataFrame]:
    """
    End-to-end SSH -> mask -> anomaly -> existing region map -> regional EOF -> ML features.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading SSH data...")
    ssh = load_ssh_data(
        data_path=data_path,
        start_date=start_date,
        freq=freq,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
    )

    print("Building ocean mask...")
    fit_ssh = ssh.sel(time=slice(None, fit_end_date))
    if fit_ssh.sizes.get("time", 0) == 0:
        raise ValueError(f"No SSH samples are available on or before fit_end_date={fit_end_date}.")
    ocean_mask = build_ocean_mask(fit_ssh, min_valid_fraction=min_valid_fraction)

    print("Computing SSH anomaly...")
    anomaly, _ = compute_ssh_anomaly(
        ssh,
        method=anomaly_method,
        smooth_window=clim_smooth_window,
        reference_end=fit_end_date,
    )

    if region_source == "map":
        print("Loading existing region map...")
        label_map = load_existing_region_map(
            region_map_path,
            ocean_mask.values,
            flipud=region_map_flipud,
        )
    elif region_source == "bounds":
        print("Building region map from bounds...")
        if regions is None:
            raise ValueError("regions must be provided when region_source='bounds'.")
        label_map = build_label_map_from_regions(
            lat=ssh.lat.values,
            lon=ssh.lon.values,
            ocean_mask=ocean_mask.values,
            regions=regions,
        )
    else:
        raise ValueError("region_source must be 'map' or 'bounds'.")
    label_da = xr.DataArray(
        label_map,
        coords={"lat": ssh.lat.values, "lon": ssh.lon.values},
        dims=("lat", "lon"),
        name="cluster_label",
    )

    print("Computing regional EOF...")
    regional_eof_results = compute_regional_eof(
        anomaly=anomaly,
        label_map=label_map,
        n_modes=n_modes,
        max_modes=max_modes,
        min_points=min_points_for_eof,
        min_valid_fraction=min_valid_fraction,
        area_weighted=True,
        fit_time_mask=np.asarray(ssh.time.values <= np.datetime64(fit_end_date)),
    )

    print("Building ML feature matrix...")
    ml_features_df, ml_feature_names = build_ml_features(regional_eof_results)
    np.save(output_dir / "region_label_map.npy", label_map.astype(np.int32, copy=False))
    ml_features_df.to_csv(output_dir / "SSH_EOF_features_100E-140E_15S-10N.csv")
    np.save(output_dir / "SSH_EOF_features_100E-140E_15S-10N.npy", ml_features_df.values.astype(np.float32))
    fit_metadata = {
        "region_map_path": str(Path(region_map_path).resolve()),
        "region_map_orientation": "north-up" if region_map_flipud else "data",
        "fit_start": str(pd.Timestamp(fit_ssh.time.values[0]).date()),
        "fit_end": fit_end_date,
        "transform_start": str(pd.Timestamp(ssh.time.values[0]).date()),
        "transform_end": str(pd.Timestamp(ssh.time.values[-1]).date()),
        "n_modes": n_modes,
        "max_modes": max_modes,
        "anomaly_reference": "fit period only",
        "ocean_mask_reference": "fit period only",
        "pca_reference": "fit period only",
        "feature_names": ml_feature_names,
        "regions": {
            str(label): {
                "selected_n_modes": int(result["selected_n_modes"]),
                "used_points": int(result["used_points"]),
                "explained_variance_ratio": [
                    float(value) for value in result["explained_variance_ratio"]
                ],
            }
            for label, result in regional_eof_results.items()
        },
    }
    (output_dir / "SSH_EOF_fit_metadata.json").write_text(
        json.dumps(fit_metadata, indent=2),
        encoding="utf-8",
    )

    print("Done.")
    print(f"Final ML feature shape: {ml_features_df.shape}")
    print(f"Final feature names: {ml_feature_names}")

    return ssh, anomaly, label_da, regional_eof_results, ml_features_df


# =========================
# 6. Minimal runnable example
# =========================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SSH regional EOF features.")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH), help="Input cropped SSH .npy directory.")
    parser.add_argument(
        "--region-map-path",
        default=str(DEFAULT_REGION_MAP_PATH),
        help="Input region label map .npy or .xlsx path.",
    )
    parser.add_argument(
        "--region-map-orientation",
        choices=["data", "north-up"],
        default="data",
        help="Use 'north-up' when the first spreadsheet row is the northernmost latitude.",
    )
    parser.add_argument("--region-source", choices=["map", "bounds"], default="map", help="Use region map labels or named bounds.")
    parser.add_argument(
        "--regions",
        nargs="+",
        default=[
            "wpac:130,140,-5,10",
            "indo:115,130,-10,5",
            "eindian:100,115,-15,-5",
        ],
        help="Region list for --region-source bounds: name:lon_min,lon_max,lat_min,lat_max.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory for EOF feature CSV/NPY.")
    parser.add_argument("--lat-min", type=float, default=-15.0)
    parser.add_argument("--lat-max", type=float, default=10.0)
    parser.add_argument("--lon-min", type=float, default=100.0)
    parser.add_argument("--lon-max", type=float, default=140.0)
    parser.add_argument("--start-date", default="1993-01-01", help="Fallback start date if filenames lack dates.")
    parser.add_argument(
        "--fit-end-date",
        default="2019-12-31",
        help="Last date used to estimate climatology, ocean mask, and EOF basis.",
    )
    parser.add_argument("--freq", default="D", help="Fallback pandas frequency if filenames lack dates.")
    parser.add_argument("--n-modes", type=parse_n_modes, default=0.92, help="Integer mode count or EVR target in (0, 1].")
    parser.add_argument("--max-modes", type=int, default=10, help="Maximum EOF modes. Use <=0 for no cap.")
    parser.add_argument("--anomaly-method", choices=["dayofyear", "month"], default="dayofyear")
    parser.add_argument("--clim-smooth-window", type=int, default=15)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95)
    parser.add_argument("--min-points-for-eof", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_modes = None if args.max_modes <= 0 else args.max_modes
    regions = parse_regions(args.regions)

    ssh, anomaly, label_da, regional_eof_results, ml_features_df = run_pipeline(
        data_path=args.data_path,
        region_map_path=args.region_map_path,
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
        min_points_for_eof=args.min_points_for_eof,
        region_source=args.region_source,
        regions=regions,
        fit_end_date=args.fit_end_date,
        region_map_flipud=args.region_map_orientation == "north-up",
    )

    print(label_da)
    print(ml_features_df.head())


if __name__ == "__main__":
    main()
