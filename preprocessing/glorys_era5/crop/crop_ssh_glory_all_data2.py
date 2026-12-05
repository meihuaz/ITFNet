from pathlib import Path

import numpy as np

INPUT_DIR = Path(r"/mnt/e/Data/ITF/SSH/SSH_glory/test")
OUTPUT_DIR = Path(r"/mnt/e/Data/ITF/SSH/SSH_glory_cropped_100E-140E_15S-10N/test")

# 根据你给的图，大致对应这个范围
LON_MIN, LON_MAX = 100.0, 140.0
LAT_MIN, LAT_MAX = -15.0, 10.0

NLON = 4320
NLAT = 2041
STEP = 1 / 12
LON_START = -180.0
LAT_START = -80.0


def coord_to_index(value, start):
    return int(round((value - start) / STEP))


def main():
    files = sorted(p for p in INPUT_DIR.rglob("*.npy") if p.stem not in {"lat", "lon", "lon_wrapped"})
    if not files:
        raise FileNotFoundError(f"No .npy files found in {INPUT_DIR}")

    sample = np.load(files[0], mmap_mode="r")
    if sample.shape[-2:] != (NLAT, NLON):
        raise ValueError(f"Unexpected shape {sample.shape[-2:]}, expected {(NLAT, NLON)}")

    lat = LAT_START + np.arange(NLAT) * STEP
    lon = LON_START + np.arange(NLON) * STEP

    lat_start = max(0, coord_to_index(LAT_MIN, LAT_START))
    lat_end = min(NLAT, coord_to_index(LAT_MAX, LAT_START) + 1)

    lon_start = max(0, coord_to_index(LON_MIN, LON_START))
    lon_end = min(NLON, coord_to_index(LON_MAX, LON_START) + 1)

    cropped_lat = lat[lat_start:lat_end]
    cropped_lon = lon[lon_start:lon_end]

    print(
        f"Crop range -> "
        f"lon: {cropped_lon[0]:.4f} ~ {cropped_lon[-1]:.4f}, "
        f"lat: {cropped_lat[0]:.4f} ~ {cropped_lat[-1]:.4f}"
    )
    print(
        f"Crop shape -> lat: {len(cropped_lat)}, lon: {len(cropped_lon)}"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 可选：把裁剪后的经纬度也保存下来，后面画图方便
    np.save(OUTPUT_DIR / "lon.npy", cropped_lon)
    np.save(OUTPUT_DIR / "lat.npy", cropped_lat)


    for file in files:
        data = np.load(file)
        if data.ndim < 2:
            print(f"Skip {file.name}: ndim < 2")
            continue

        cropped = data[..., lat_start:lat_end, lon_start:lon_end]

        save_path = OUTPUT_DIR / file.name
        np.save(Path(str(save_path).replace('.nc', '')), cropped)
        # np.save(OUTPUT_DIR / file.name, cropped)
        print(f"{file.name}: {data.shape} -> {cropped.shape}")


    print("Done.")


if __name__ == "__main__":
    main()
