from pathlib import Path

import h5py
import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_DIR = Path("/mnt/d/Data")
OUTPUT_DIR = Path("/mnt/d/cropped_100E-140E_15S-10N")
PREVIEW_NAME = "cropped_preview.png"
OVERWRITE_EXISTING = False

DATASET_BY_DIR = {
    "taux": "iews",
    "tauy": "inss",
}

LON_MIN, LON_MAX = 100.0, 140.0
LAT_MIN, LAT_MAX = -15.0, 10.0


def get_data_name(path: Path, ds) -> str:
    data_name = DATASET_BY_DIR.get(path.parent.name.lower())
    if data_name is not None and data_name in ds:
        return data_name

    candidates = [
        name for name in ds.keys()
        if name not in {"number", "valid_time", "latitude", "longitude", "expver"}
        and getattr(ds[name], "ndim", 0) >= 2
    ]
    if len(candidates) != 1:
        raise ValueError(f"{path.name}: cannot infer SSW variable from {candidates}")
    return candidates[0]


def clean_fill_values(data: np.ndarray, fill_value: float) -> np.ndarray:
    data = data.astype(np.float32, copy=False)
    if np.isfinite(fill_value):
        data[np.isclose(data, fill_value)] = np.nan
    data[np.isclose(data, -9999.0)] = np.nan
    data[np.isclose(data, -32767.0)] = np.nan
    return data


def read_nc_h5(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    with h5py.File(path, "r") as ds:
        data_name = get_data_name(path, ds)
        data = ds[data_name][:].astype(np.float32)
        lon = ds["longitude"][:].astype(np.float32)
        lat = ds["latitude"][:].astype(np.float32)
        fill_value = float(np.asarray(ds[data_name].attrs.get("_FillValue", np.nan)).reshape(-1)[0])

    return clean_fill_values(data, fill_value), lon, lat, data_name


def read_nc_scipy(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    with xr.open_dataset(path, engine="scipy") as ds:
        data_name = get_data_name(path, ds)
        fill_value = float(np.asarray(ds[data_name].attrs.get("_FillValue", np.nan)).reshape(-1)[0])
        data = ds[data_name].values.astype(np.float32)
        lon = ds["longitude"].values.astype(np.float32)
        lat = ds["latitude"].values.astype(np.float32)

    return clean_fill_values(data, fill_value), lon, lat, data_name


def read_nc(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if path.stat().st_size == 0:
        raise OSError(f"Empty file: {path}")

    try:
        data, lon, lat, data_name = read_nc_h5(path)
    except OSError:
        data, lon, lat, data_name = read_nc_scipy(path)

    lon = ((lon + 180.0) % 360.0) - 180.0
    lon_order = np.argsort(lon)
    lon = lon[lon_order]
    data = data[..., lon_order]

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        data = data[..., ::-1, :]

    return data, lon, lat, data_name


def save_preview(data: np.ndarray, lon: np.ndarray, lat: np.ndarray, save_path: Path, title: str) -> None:
    data2d = data.reshape(-1, data.shape[-2], data.shape[-1])[0]
    finite = np.isfinite(data2d)
    kwargs = {}
    if finite.any():
        vmin, vmax = np.nanpercentile(data2d, [2, 98])
        kwargs["vmin"] = float(vmin)
        kwargs["vmax"] = float(vmax)

    fig, ax = plt.subplots(figsize=(10, 6))
    mesh = ax.pcolormesh(lon, lat, data2d, shading="auto", cmap="coolwarm", **kwargs)
    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.colorbar(mesh, ax=ax, label="SSW")
    plt.savefig(save_path, dpi=60, bbox_inches="tight")
    plt.close(fig)
 


def save_npy(path: Path, data: np.ndarray) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, data)
    except PermissionError as exc:
        raise PermissionError(f"Cannot write numpy file: {path}") from exc


def main() -> None:
    files = sorted(INPUT_DIR.rglob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No .nc files found in {INPUT_DIR}")

    skipped_files: list[str] = []
    sample_data = lon = lat = None
    for file in files:
        try:
            sample_data, lon, lat, _ = read_nc(file)
            break
        except Exception as exc:
            skipped_files.append(f"{file}: {exc}")

    if sample_data is None or lon is None or lat is None:
        raise OSError(f"No readable .nc files found in {INPUT_DIR}")

    lon_mask = (lon >= LON_MIN) & (lon <= LON_MAX)
    lat_mask = (lat >= LAT_MIN) & (lat <= LAT_MAX)
    if not lon_mask.any() or not lat_mask.any():
        raise ValueError("Crop range is outside the longitude/latitude grid.")

    cropped_lon = lon[lon_mask]
    cropped_lat = lat[lat_mask]
    print(f"Crop range -> lon: {cropped_lon[0]:.4f} ~ {cropped_lon[-1]:.4f}, lat: {cropped_lat[0]:.4f} ~ {cropped_lat[-1]:.4f}")
    print(f"Crop shape -> lat: {cropped_lat.size}, lon: {cropped_lon.size}")
    print(f"Output dir -> {OUTPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    preview_saved = False

    # files = files[10400:11700]
    for file in files:
        try:
            data, lon_this, lat_this, data_name = read_nc(file)
        except Exception as exc:
            skipped_files.append(f"{file}: {exc}")
            print(f"Skip unreadable file: {file.name} ({exc})")
            continue

        if data.shape[-2:] != sample_data.shape[-2:]:
            raise ValueError(f"{file.name}: shape mismatch {data.shape[-2:]} != {sample_data.shape[-2:]}")
        if not np.allclose(lon_this, lon) or not np.allclose(lat_this, lat):
            raise ValueError(f"{file.name}: longitude/latitude grid differs from the first file")

        cropped = data[..., lat_mask, :][..., :, lon_mask]

        if not preview_saved:
            save_preview(cropped, cropped_lon, cropped_lat, OUTPUT_DIR / PREVIEW_NAME, f"Cropped SSW preview: {file.name} ({data_name})")
            preview_saved = True

        output_file = (OUTPUT_DIR / file.relative_to(INPUT_DIR)).with_suffix(".npy")
        if output_file.exists() and not OVERWRITE_EXISTING:
            print(f"Skip existing output: {output_file.name}")
            continue

        save_npy(output_file, cropped)
        print(f"{file.name} ({data_name}): {data.shape} -> {cropped.shape}")

    save_npy(OUTPUT_DIR / "lon.npy", cropped_lon)
    save_npy(OUTPUT_DIR / "lat.npy", cropped_lat)
    if skipped_files:
        (OUTPUT_DIR / "skipped_files.txt").write_text("\n".join(skipped_files), encoding="utf-8")
        print(f"Skipped unreadable files: {len(skipped_files)}")
    print("Done.")


if __name__ == "__main__":
    main()
