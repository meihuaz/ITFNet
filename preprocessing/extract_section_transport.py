#!/usr/bin/env python
"""
Extract transport time series through 8 Indonesian passages from GLORYS NPY files.

Passages included by default:
1. Java Sea
2. Makassar Strait
3. Maluku Strait
4. Halmahera Strait
5. Torres Strait
6. Timor Passage
7. Ombai Strait
8. Lombok Strait

The script scans a directory of packed GLORYS files, parses time information
from each filename, computes transport for each passage, and writes the results
as a time-series CSV.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import numpy as np
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import pubfig as pf

DEFAULT_DATA = r"E:\Data\glory\mercatorglorys12v1_gl12_mean_20211218_R20211222.npy"


LAT_START = -80.0
LAT_END = 90.0
LON_START = -180.0
DLAT = 1.0 / 12.0
DLON = 1.0 / 12.0
EARTH_RADIUS = 6_371_000.0

DEPTH_CENTERS_M = np.array(
    [
        0.494025,
        1.541375,
        2.645669,
        3.819495,
        5.078224,
        6.440614,
        7.929560,
        9.572997,
        11.405000,
        13.467140,
        15.810070,
        18.495560,
        21.598820,
        25.211410,
        29.444730,
        34.434150,
        40.344050,
        47.373690,
        55.764290,
        65.807270,
        77.853850,
        92.326070,
        109.729300,
        130.666000,
        155.850700,
        186.125600,
        222.475200,
        266.040300,
        318.127400,
        380.213000,
        453.937700,
        541.088900,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class LoadedFields:
    u: np.ndarray | None
    v: np.ndarray
    layout: str
    nlat: int
    nlon: int


def load_raw_3d(path: str) -> np.ndarray:
    raw = np.load(path, mmap_mode="r")
    if raw.ndim == 4:
        if raw.shape[0] == 1:
            raw = raw[0]
        else:
            # 兼容 (time, level, lat, lon) 这种布局，默认取第一个时次。
            raw = raw[0]
    if raw.ndim != 3:
        raise ValueError(
            "Expected raw data with shape (depth_or_channel, lat, lon) or "
            f"(time_or_batch, depth_or_channel, lat, lon), got {raw.shape}"
        )
    return raw


def load_fields(path: str) -> LoadedFields:
    raw = load_raw_3d(path)
    nlevels, nlat, nlon = raw.shape
    nz = DEPTH_CENTERS_M.size

    u = raw[:nz]
    v = raw[nz : 2 * nz]
    return LoadedFields(u=u, v=v, layout="packed_u_v_s_t_2d", nlat=nlat, nlon=nlon)



def build_lat_lon(nlat: int, nlon: int) -> tuple[np.ndarray, np.ndarray]:
    lat = LAT_START + np.arange(nlat, dtype=np.float64) * DLAT
    lon = LON_START + np.arange(nlon, dtype=np.float64) * DLON
    if not np.isclose(lat[-1], LAT_END):
        raise ValueError(
            f"Latitude grid does not match the expected 1/12 degree GLORYS grid: lat[-1]={lat[-1]:.6f}"
        )
    return lat, lon


def layer_thickness(depth_centers: np.ndarray) -> np.ndarray:
    edges = np.empty(depth_centers.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (depth_centers[:-1] + depth_centers[1:])
    edges[0] = 0.0
    edges[-1] = depth_centers[-1] + 0.5 * (depth_centers[-1] - depth_centers[-2])
    return np.diff(edges)


def nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.abs(values - target).argmin())


def normalize_longitude(lon: float) -> float:
    return ((lon + 180.0) % 360.0) - 180.0


@dataclass(frozen=True)
class Passage:
    index: int
    key: str
    zh_name: str
    en_name: str
    lon1: float
    lat1: float
    lon2: float
    lat2: float
    sign: int
    confidence: str
    positive_direction: str
    note: str


# Endpoints chosen to visually match the user-provided section map.
# Endpoint ordering is set so that, for zonal-like transects, west->east and,
# for meridional-like transects, north->south. This keeps the old sign
# convention reasonably close to the original script.
PASSAGES: tuple[Passage, ...] = (
    # 1 爪哇海 Java Sea（绿色垂直截面）
    Passage(1, "java", "爪哇海", "Java Sea",
            112.4, -3.3, 112.4, -6.9, 1,
            "map-aligned", "eastward into the Indonesian seas",
            "Green vertical section aligned to the user map in the eastern Java Sea."),

    # 2 望加锡海峡 Makassar Strait（绿色斜截面）
    Passage(2, "makassar", "望加锡海峡", "Makassar Strait", 
            118.6, 0.85, 120.3, 0.85, -1,
            "map-aligned", "southward into the Indonesian seas",
            "Green oblique transect aligned to the user map through Makassar Strait."),

    # 3 马鲁古海峡 Maluku Strait（绿色斜截面）
    Passage(3, "maluku", "马鲁古海峡", "Maluku Strait", 
            125, 1.1, 127.5, 1.1, -1,
            "map-aligned", "southward into the Indonesian seas",
            "Green oblique transect aligned to the user map through the Maluku opening."),

    # 4 哈马黑拉海峡 Halmahera Strait（绿色斜截面）
    Passage(4, "halmahera", "哈马黑拉海峡", "Halmahera Strait", 
            128.3, -0.9, 130.4, -0.9, -1,
            "map-aligned", "southward into the Indonesian seas",
            "Green oblique transect aligned to the user map west of Halmahera."),

    # 5 托雷斯海峡 Torres Strait（绿色垂直截面）
    Passage(5, "torres", "托雷斯海峡", "Torres Strait",  
            142.5, -9.2, 142.5, -10.9, -1,
            "map-aligned", "westward into the Indonesian seas",
            "Green vertical section aligned to the user map near Torres Strait."),

    # 6 帝汶海峡 Timor Passage
    Passage(6, "timor", "帝汶海峡", "Timor Passage",  
            126.0, -9.0, 126.0, -14.4, -1,
            "map-aligned", "westward toward the Indian Ocean",
            "Vertical section aligned to the map near 126.2E."),

    # 7 翁拜海峡 Ombai Strait
    Passage(7, "ombai", "翁拜海峡", "Ombai Strait",  
            124.9, -8.3, 124.9, -9.1, -1,
            "map-aligned", "southward toward the Indian Ocean",
            "Short zonal transect aligned to the map across Ombai Strait."),

    # 8 龙目海峡 Lombok Strait
    Passage(8, "lombok", "龙目海峡", "Lombok Strait",  
            115.5, -8.5, 116.1, -8.5, -1,
            "map-aligned", "southward toward the Indian Ocean",
            "Oblique transect aligned to the map through Lombok Strait."),
)

PASSAGE_BY_KEY = {passage.key: passage for passage in PASSAGES}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute transport through eight Indonesian passages from a GLORYS NPY file."
    )
    parser.add_argument("--data", default=DEFAULT_DATA, help="Path to the GLORYS NPY file")
    parser.add_argument(
        "--passages",
        default="all",
        help="Comma-separated passage keys or indices, for example 'makassar,lombok' or '2,9'.",
    )
    parser.add_argument(
        "--csv",
        default="result.csv",
        help="Optional path to save the results as CSV.",
    )
    parser.add_argument(
        "--map",
        default="passage_map.svg",
        help="Optional path to save a simple SVG map of the passage sections.",
    )
    return parser.parse_args()


def parse_selected_passages(spec: str) -> list[Passage]:
    if spec.strip().lower() == "all":
        return list(PASSAGES)

    selected: list[Passage] = []
    seen: set[str] = set()

    for token in (part.strip().lower() for part in spec.split(",")):
        if not token:
            continue

        passage: Passage | None = None
        if token.isdigit():
            idx = int(token)
            passage = next((item for item in PASSAGES if item.index == idx), None)
        else:
            passage = PASSAGE_BY_KEY.get(token)

        if passage is None:
            valid = ", ".join(f"{item.index}:{item.key}" for item in PASSAGES)
            raise ValueError(f"Unknown passage '{token}'. Valid choices: {valid}")

        if passage.key not in seen:
            selected.append(passage)
            seen.add(passage.key)

    return selected


def lonlat_distance_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    mean_lat = np.deg2rad(0.5 * (lat1 + lat2))
    dx = EARTH_RADIUS * np.cos(mean_lat) * np.deg2rad(lon2 - lon1)
    dy = EARTH_RADIUS * np.deg2rad(lat2 - lat1)
    return float(np.hypot(dx, dy))


def sample_transect_indices(lat: np.ndarray, lon: np.ndarray, passage: Passage) -> list[tuple[int, int]]:
    lon1 = normalize_longitude(passage.lon1)
    lon2 = normalize_longitude(passage.lon2)
    n_lon = abs(lon2 - lon1) / DLON
    n_lat = abs(passage.lat2 - passage.lat1) / DLAT
    n_steps = max(int(np.ceil(max(n_lon, n_lat))), 1) + 1

    sample_lons = np.linspace(lon1, lon2, n_steps)
    sample_lats = np.linspace(passage.lat1, passage.lat2, n_steps)

    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for lo, la in zip(sample_lons, sample_lats):
        ix = nearest_index(lon, lo)
        iy = nearest_index(lat, la)
        pair = (iy, ix)
        if pair not in seen:
            pairs.append(pair)
            seen.add(pair)
    return pairs


def compute_segment_metrics(lat: np.ndarray, lon: np.ndarray, pairs: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-point ds, lon, lat arrays along the snapped transect."""
    if len(pairs) == 0:
        raise ValueError("Transect sampling returned no points.")

    point_lons = np.array([lon[ix] for iy, ix in pairs], dtype=np.float64)
    point_lats = np.array([lat[iy] for iy, ix in pairs], dtype=np.float64)

    if len(pairs) == 1:
        ds = np.array([EARTH_RADIUS * np.deg2rad(max(DLON, DLAT))], dtype=np.float64)
        return ds, point_lons, point_lats

    seg_lengths = np.array(
        [
            lonlat_distance_m(point_lons[i], point_lats[i], point_lons[i + 1], point_lats[i + 1])
            for i in range(len(pairs) - 1)
        ],
        dtype=np.float64,
    )

    ds = np.empty(len(pairs), dtype=np.float64)
    ds[0] = 0.5 * seg_lengths[0]
    ds[-1] = 0.5 * seg_lengths[-1]
    if len(pairs) > 2:
        ds[1:-1] = 0.5 * (seg_lengths[:-1] + seg_lengths[1:])
    return ds, point_lons, point_lats


def transect_unit_normal(passage: Passage) -> tuple[float, float]:
    """Left-hand normal of endpoint1->endpoint2 in local tangent plane.

    For west->east transects this points roughly northward; for north->south
    transects this points roughly eastward. This choice is convenient because it
    stays close to the original sign convention when endpoints are ordered as in
    PASSAGES.
    """
    lon1 = normalize_longitude(passage.lon1)
    lon2 = normalize_longitude(passage.lon2)
    mean_lat = np.deg2rad(0.5 * (passage.lat1 + passage.lat2))
    dx = EARTH_RADIUS * np.cos(mean_lat) * np.deg2rad(lon2 - lon1)
    dy = EARTH_RADIUS * np.deg2rad(passage.lat2 - passage.lat1)
    length = np.hypot(dx, dy)
    if length == 0:
        raise ValueError(f"Passage '{passage.key}' has zero-length endpoints.")
    tx = dx / length
    ty = dy / length
    nx = -ty
    ny = tx
    return float(nx), float(ny)


def compute_passage_transport(
    passage: Passage,
    u: np.ndarray | None,
    v: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[float, dict[str, float]]:
    if u is None:
        raise ValueError(f"Passage '{passage.key}' requires u velocity, but u was not available.")

    pairs = sample_transect_indices(lat, lon, passage)
    if len(pairs) == 0:
        raise ValueError(f"Passage '{passage.key}' has no sampled grid cells.")

    ds, snapped_lons, snapped_lats = compute_segment_metrics(lat, lon, pairs)
    dz = layer_thickness(DEPTH_CENTERS_M)[:, None]
    nx, ny = transect_unit_normal(passage)

    u_section = np.asarray([u[:, iy, ix] for iy, ix in pairs], dtype=np.float64).T  # [z, n]
    v_section = np.asarray([v[:, iy, ix] for iy, ix in pairs], dtype=np.float64).T  # [z, n]
    normal_velocity = u_section * nx + v_section * ny
    cell_transport_m3s = normal_velocity * dz * ds[None, :]
    transport_sv = passage.sign * np.nansum(cell_transport_m3s) / 1e6

    wet_mask = np.isfinite(normal_velocity)
    details = {
        "lon1": float(snapped_lons[0]),
        "lat1": float(snapped_lats[0]),
        "lon2": float(snapped_lons[-1]),
        "lat2": float(snapped_lats[-1]),
        "wet_cells": float(wet_mask.sum()),
        "section_points": float(len(pairs)),
        "normal_x": nx,
        "normal_y": ny,
    }
    return float(transport_sv), details


def write_csv(output_path: Path, rows: list[dict[str, str | float | int]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "index",
        "key",
        "zh_name",
        "en_name",
        "lon1",
        "lat1",
        "lon2",
        "lat2",
        "section_points",
        "wet_cells",
        "transport_sv",
        "positive_direction",
        "note",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_csv_row(
    passage: Passage,
    details: dict[str, float],
    transport_sv: float,
) -> dict[str, str | float | int]:
    return {
        "index": passage.index,
        "key": passage.key,
        "zh_name": passage.zh_name,
        "en_name": passage.en_name,
        "lon1": details["lon1"],
        "lat1": details["lat1"],
        "lon2": details["lon2"],
        "lat2": details["lat2"],
        "section_points": int(details["section_points"]),
        "wet_cells": int(details["wet_cells"]),
        "transport_sv": transport_sv,
        "positive_direction": passage.positive_direction,
        "note": passage.note,
    }


def save_passage_map(output_path: Path, passages: list[Passage]) -> None:
    """Draw a publication-style map of the passage extraction sections."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "text.color": "#172033",
            "axes.edgecolor": "#475569",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(7.2, 3.75), layout="constrained")
    proj = ccrs.PlateCarree()
    ax = fig.add_subplot(1, 1, 1, projection=proj)

    ax.set_extent([104, 146, -16, 5], crs=proj)

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#FBFCFE", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#E5E9EF", zorder=1)
    ax.add_feature(
        cfeature.COASTLINE.with_scale("50m"),
        edgecolor="#667085",
        linewidth=0.55,
        zorder=2,
    )

    ax.gridlines(
        draw_labels=False,
        linewidth=0.45,
        alpha=0.75,
        linestyle="-",
        color="#D8DEE8",
        zorder=0,
    )

    ax.set_xticks([105, 115, 125, 135, 145], crs=proj)
    ax.set_yticks([-15, -10, -5, 0, 5], crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.tick_params(length=3, width=0.7, colors="#475569")

    section_color = "#2F6F9F"
    label_offsets = {
        "java": (-11, 0),
        "makassar": (0, 9),
        "maluku": (0, 9),
        "halmahera": (0, -12),
        "torres": (10, 0),
        "timor": (10, 0),
        "ombai": (-12, 0),
        "lombok": (0, -12),
    }
    for passage in passages:
        lon1 = passage.lon1
        lat1 = passage.lat1
        lon2 = passage.lon2
        lat2 = passage.lat2

        # A thin white underlay keeps short sections visible over coastlines.
        ax.plot(
            [lon1, lon2],
            [lat1, lat2],
            color="white",
            linewidth=4.0,
            transform=proj,
            solid_capstyle="round",
            zorder=4,
        )
        ax.plot(
            [lon1, lon2],
            [lat1, lat2],
            color=section_color,
            linewidth=2.3,
            transform=proj,
            solid_capstyle="round",
            zorder=5,
        )

        mid_lon = 0.5 * (lon1 + lon2)
        mid_lat = 0.5 * (lat1 + lat2)
        ax.annotate(
            str(passage.index),
            xy=(mid_lon, mid_lat),
            xycoords=proj._as_mpl_transform(ax),
            xytext=label_offsets.get(passage.key, (0, 8)),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#172033",
            bbox={
                "boxstyle": "circle,pad=0.18",
                "facecolor": "white",
                "edgecolor": section_color,
                "linewidth": 0.8,
            },
            zorder=7,
        )

    # Keep the number-to-passage mapping visible in the figure itself so the
    # reader does not need to repeatedly consult the caption.
    legend_lines = (
        "1 Java Sea     5 Torres\n"
        "2 Makassar     6 Timor\n"
        "3 Maluku       7 Ombai\n"
        "4 Halmahera    8 Lombok"
    )
    ax.text(
        0.015,
        0.025,
        legend_lines,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        fontfamily="DejaVu Sans Mono",
        linespacing=1.35,
        color="#172033",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#AAB4C3",
            "linewidth": 0.6,
            "alpha": 0.94,
        },
        zorder=8,
    )

    export_spec = pf.FigureSpec(
        name="itf_ieee",
        font_family="DejaVu Sans",
        design_dpi=96,
        single_column_mm=89,
        double_column_mm=183,
        default_raster_dpi=600,
        background_color="#FFFFFF",
    )
    pf.batch_export(
        fig,
        output_path.with_suffix(""),
        formats=("pdf", "svg", "png"),
        spec=export_spec,
        width="double",
        height_mm=95,
        dpi=600,
        trim=False,
    )
    plt.close(fig)

    
def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"File does not exist: {data_path}")

    passages = parse_selected_passages(args.passages)
    fields = load_fields(str(data_path))
    lat, lon = build_lat_lon(fields.nlat, fields.nlon)

    print(f"Data file: {data_path}")
    print(f"Detected layout: {fields.layout}")
    if fields.u is not None:
        print(f"Extracted u shape: {fields.u.shape}")
    print(f"Extracted v shape: {fields.v.shape}")
    print()
    print("Selected passages:")
    for passage in passages:
        print(
            f"  {passage.index}. {passage.zh_name} ({passage.en_name})"
            f" [{passage.key}, {passage.confidence}]"
        )
    print()

    csv_rows: list[dict[str, str | float | int]] = []
    for passage in passages:
        transport_sv, details = compute_passage_transport(
            passage=passage,
            u=fields.u,
            v=fields.v,
            lat=lat,
            lon=lon,
        )

        print(f"Computed transport for passage '{passage.key}': {transport_sv:.6f} Sv")

        if details["wet_cells"] <= 0:
            raise ValueError(
                f"Passage '{passage.key}' has no wet cells on the selected section. "
                "Please adjust the section coordinates."
            )
        if details["wet_cells"] < 10:
            print(
                f"Warning: passage '{passage.key}' only has {int(details['wet_cells'])} wet cells. "
                "The section may be poorly placed."
            )

        print(f"{passage.index}. {passage.zh_name} ({passage.en_name})")
        print(
            f"   Section endpoints: "
            f"({details['lon1']:.4f}, {details['lat1']:.4f}) -> "
            f"({details['lon2']:.4f}, {details['lat2']:.4f})"
        )
        print(f"   Section points used: {int(details['section_points'])}")
        print(f"   Wet cells used: {int(details['wet_cells'])}")
        print(f"   Confidence: {passage.confidence}")
        print(f"   Positive direction: {passage.positive_direction}")
        print(f"   Transport: {transport_sv:.6f} Sv")
        print(f"   Note: {passage.note}")
        print()

        csv_rows.append(build_csv_row(passage, details, transport_sv))

    if args.csv:
        csv_path = Path(args.csv)
        write_csv(csv_path, csv_rows)
        print(f"Saved CSV: {csv_path}")
    if args.map:
        map_path = Path(args.map)
        save_passage_map(map_path, passages)
        print(f"Saved map: {map_path}")


if __name__ == "__main__":
    main()
