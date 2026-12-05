"""Publication-grade Figure 1: Eight GLORYS transport extraction sections & ITF bathymetric setting.

Follows the unified AGU / JGR: Oceans visual style specification (`style_spec.py`),
uses in-package 1-arc-minute ETOPO1 bathymetry (`strait_analyses/axis_pressure_20261111/bathymetry.npz`),
10m Natural Earth coastlines, and exact oriented section endpoints matching Table A1 of the manuscript.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import cartopy.crs as ccrs
import cartopy.feature as cfeature

PLOT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PLOT_ROOT.parent
OUT_FIG = PLOT_ROOT / "figures"
OUT_PNG = PLOT_ROOT / "figures"

#Unified AGU / JGR Ocean-Climate Palette (Colorblind-safe & Print-verified)
PALETTE = {
    # Ink hierarchy
    "ink": "#172033",          # Primary titles, panel labels, primary values
    "ink_mid": "#334155",      # Axis labels, spines, active ticks
    "ink_muted": "#5B6777",    # Subtitles, secondary annotations, footnotes
    "ink_faint": "#7B8794",    # Inactive region labels, placeholders

    # Lines & structural surfaces
    "spine": "#334155",        # Axis frame / spine stroke (0.65 pt)
    "grid": "#DCE3EC",         # Subtle reference gridlines (0.45 pt)
    "divider": "#94A3B8",      # Group / regime separators

    # Cartographic surfaces (shared across Fig 1, Fig 2 mini-maps, Fig 4, App B1-B4)
    "ocean_bg": "#F8FAFD",     # Clean open ocean background
    "ocean_inactive": "#EEF2F7",  # Unselected / non-positive ocean subregion
    "land": "#E4E8EE",         # Warm neutral stone-gray land mass
    "coast": "#64748B",        # Crisp land-ocean coastline stroke
    "reg_border": "#8FA0B3",   # Subregion boundary stroke

    # Data & schematic accents (shared across Fig 1, Fig 2, Fig 3a, Fig 5c-d, Fig C1)
    "blue_main": "#286E9A",    # Primary ocean steel-blue fill / line
    "blue_dark": "#1B4B6B",    # Primary ocean dark stroke / emphasis
    "blue_soft": "#EBF3FA",    # Soft ocean-blue card / highlight tint
    "slate_fill": "#DCE4EE",   # Secondary / reference bar fill
    "slate_edge": "#8D9DB0",   # Secondary / reference bar stroke
    "amber_main": "#B87324",   # Wind / gate / warm physical accent
    "amber_dark": "#8A5212",   # Warm accent dark stroke
    "amber_soft": "#FDF4E7",   # Soft warm card tint
    "teal_main": "#2F7F80",    # Auxiliary encoder / state accent
    "teal_soft": "#E9F5F5",    # Soft teal card tint
    "seafloor": "#E5E8EE",     # Below-seafloor cell fill
}


def apply_academic_style(base_size: float = 8.0) -> str:
    """Register Arial TrueType fonts if available and apply unified rcParams."""
    win_fonts = Path("/mnt/c/Windows/Fonts")
    font_name = "DejaVu Sans"
    if (win_fonts / "arial.ttf").exists():
        for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
            fpath = win_fonts / fname
            if fpath.exists():
                fm.fontManager.addfont(str(fpath))
        font_name = "Arial"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_name, "DejaVu Sans"],
        "font.size": base_size,
        "axes.titlesize": base_size + 0.8,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 0.8,
        "ytick.labelsize": base_size - 0.8,
        "legend.fontsize": base_size - 0.8,
        "text.color": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink_mid"],
        "ytick.color": PALETTE["ink_mid"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "mathtext.fontset": "custom",
        "mathtext.rm": font_name,
        "mathtext.it": f"{font_name}:italic",
        "mathtext.bf": f"{font_name}:bold",
        "mathtext.sf": font_name,
        "mathtext.fallback": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })
    return font_name


def make_share_cmap() -> LinearSegmentedColormap:
    """Perceptually smooth ocean-blue sequential colormap for 0-100% shares."""
    stops = [
        (0.00, "#F5F9FE"),
        (0.12, "#DFECF8"),
        (0.30, "#B7D5EE"),
        (0.52, "#6BAED6"),
        (0.76, "#2B7BBA"),
        (1.00, "#0B4079"),
    ]
    cmap = LinearSegmentedColormap.from_list("agu_ocean_share", stops, N=256)
    cmap.set_under(PALETTE["ocean_inactive"])
    cmap.set_bad(PALETTE["land"])
    return cmap


def make_corr_cmap() -> tuple[LinearSegmentedColormap, Normalize]:
    """Unified correlation colormap over [-0.2, 1.0] matching the ocean-blue family."""
    vmin, vmax = -0.2, 1.0
    def pos(val: float) -> float:
        return (val - vmin) / (vmax - vmin)

    stops = [
        (pos(-0.20), "#EAE5DF"),   # Subtle warm stone for slight negative r
        (pos(0.00),  "#F8FAFC"),   # Crisp neutral white-slate at r = 0
        (pos(0.20),  "#DFECF8"),
        (pos(0.42),  "#A9CEE9"),
        (pos(0.64),  "#569ECC"),
        (pos(0.84),  "#2167A4"),
        (pos(1.00),  "#0B3C73"),
    ]
    cmap = LinearSegmentedColormap.from_list("agu_ocean_corr", stops, N=256)
    return cmap, Normalize(vmin=vmin, vmax=vmax)


def fmt_lon(deg: float) -> str:
    d = int(round(abs(deg)))
    if abs(deg) < 1e-6 or abs(abs(deg) - 180) < 1e-6:
        return f"{d}\N{DEGREE SIGN}"
    hemi = "E" if deg > 0 else "W"
    return f"{d}\N{DEGREE SIGN}{hemi}"


def fmt_lat(deg: float) -> str:
    d = int(round(abs(deg)))
    if abs(deg) < 1e-6:
        return "0\N{DEGREE SIGN}"
    hemi = "N" if deg > 0 else "S"
    return f"{d}\N{DEGREE SIGN}{hemi}"


def fmt_signed(val: float, decimals: int = 2) -> str:
    """Format numbers using true Unicode minus sign U+2212."""
    s = f"{val:.{decimals}f}"
    if s.startswith("-0.") and float(s) == 0.0:
        s = s[1:]
    return s.replace("-", "\u2212")


def export_figure(fig: plt.Figure, stem: str, also_fig_png: bool = False, dpi_preview: int = 450) -> None:
    """Export vector PDF + SVG to staging/fig/ and high-DPI PNG preview."""
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / f"{stem}.pdf", facecolor="white")
    fig.savefig(OUT_FIG / f"{stem}.svg", facecolor="white")
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=dpi_preview, facecolor="white")
    if also_fig_png:
        fig.savefig(OUT_FIG / f"{stem}.png", dpi=600, facecolor="white")


@dataclass(frozen=True)
class SectionSpec:
    idx: int
    key: str
    short_name: str
    full_name: str
    lon1: float
    lat1: float
    lon2: float
    lat2: float
    mean_sv: float
    pos_dir_symbol: str   # positive (throughflow) direction: E, W, N or S
    badge_offset_pt: tuple[float, float]
    arrow_len_deg: float


# Exact endpoints, positive directions, and 1993-2024 mean transport from Manuscript Section 2 & Appendix Table A1.
# Positive Q is the mean throughflow direction: E for Java Sea; S for Makassar, Maluku, Halmahera, Lombok; W for Torres, Timor, Ombai.
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(1, "java",      "Java Sea",  "Java Sea",         112.4, -3.3, 112.4,  -6.9, +0.84, "E", (-13.5,   0.0), 1.15),
    SectionSpec(2, "makassar",  "Makassar",  "Makassar Strait",  119.0,  0.8, 120.3,   0.8, +9.58, "S", ( -9.5,  10.5), 1.15),
    SectionSpec(3, "maluku",    "Maluku",    "Maluku Passage",   125.0,  1.1, 127.5,   1.1, +3.50, "S", (  0.0,  11.5), 1.15),
    SectionSpec(4, "halmahera", "Halmahera", "Halmahera Passage",128.3, -0.9, 130.4,  -0.9, +2.69, "S", ( 11.5,   9.5), 1.10),
    SectionSpec(5, "torres",    "Torres",    "Torres Strait",    142.5, -9.2, 142.5, -10.9, +0.42, "W", ( 13.5,   0.0), 1.10),
    SectionSpec(6, "timor",     "Timor",     "Timor Passage",    126.0, -9.0, 126.0, -14.4, +9.05, "W", ( 13.5,  -4.0), 1.15),
    SectionSpec(7, "ombai",     "Ombai",     "Ombai Strait",     124.9, -8.3, 124.9,  -9.1, +4.96, "W", (  0.0,  12.5), 0.95),
    SectionSpec(8, "lombok",    "Lombok",    "Lombok Strait",    115.5, -8.5, 116.1,  -8.5, +3.31, "S", (  0.0,  12.5), 1.05),
)


def make_bathymetry_cmap() -> tuple[ListedColormap, BoundaryNorm, list[int]]:
    """Refined cartographic ocean bathymetry palette emphasizing shelf (0-200 m) vs. deep basins."""
    levels = [0, 50, 100, 200, 500, 1000, 2000, 3000, 4000, 5000, 6000]
    colors = [
        "#F7FBFE",  # 0-50 m: very shallow Sunda/Sahul shelf (Java Sea, Torres)
        "#EDF5FC",  # 50-100 m: shallow shelf
        "#E0EEF9",  # 100-200 m: outer shelf break
        "#CFE3F4",  # 200-500 m: upper slope / sill depth
        "#BDD7EE",  # 500-1000 m: intermediate passage depth
        "#A7C8E6",  # 1000-2000 m: deep strait basins
        "#91B8DD",  # 2000-3000 m: Makassar / Timor trough
        "#7CA7D3",  # 3000-4000 m: Banda / Sulawesi / Indian Ocean
        "#6896C8",  # 4000-5000 m: abyssal plain
        "#5584BC",  # 5000-6000 m: deep trench
        "#4674AE",  # >6000 m: Java/Philippine trench extension
    ]
    cmap = ListedColormap(colors[:-1], name="agu_bathy")
    cmap.set_over(colors[-1])
    cmap.set_bad(PALETTE["land"])
    norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)
    return cmap, norm, levels


def load_bathymetry(extent: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 1-arc-minute ETOPO1 ocean depth (positive downward in m) within map extent."""
    bathy_path = PROJECT_ROOT / "strait_analyses" / "axis_pressure_20261111" / "bathymetry.npz"
    data = np.load(bathy_path)
    lon = data["lon"]
    lat = data["lat"]
    z = data["z"]

    lon_min, lon_max, lat_min, lat_max = extent
    pad = 0.25
    ix = (lon >= lon_min - pad) & (lon <= lon_max + pad)
    iy = (lat >= lat_min - pad) & (lat <= lat_max + pad)
    lon_sub = lon[ix]
    lat_sub = lat[iy]
    z_sub = z[np.ix_(iy, ix)].astype(np.float32)

    depth_m = np.where(z_sub < 0.0, -z_sub, np.nan)
    return lon_sub, lat_sub, depth_m


def draw_curved_pathway(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    proj: ccrs.Projection,
    rad: float = 0.18,
    lw: float = 1.35,
    ls: str = "-",
    alpha: float = 0.82,
) -> None:
    """Draw smooth schematic ITF pathway segments with clean directional arrowheads."""
    halo_color = "#FFFFFF"
    flow_color = "#1E6B7B"  # Distinct deep ocean-teal for background schematic circulation
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        is_last = i == len(pts) - 2
        style_fg = "-|>,head_length=4.2,head_width=2.5" if is_last else "-"
        conn = f"arc3,rad={rad}"

        # Subtle white halo for legibility over depth contours
        halo = FancyArrowPatch(
            p0, p1,
            connectionstyle=conn,
            arrowstyle="-",
            linewidth=lw + 1.5,
            color=halo_color,
            alpha=0.55,
            transform=proj,
            zorder=2.6,
        )
        ax.add_patch(halo)

        fg = FancyArrowPatch(
            p0, p1,
            connectionstyle=conn,
            arrowstyle=style_fg,
            linewidth=lw,
            linestyle=ls,
            color=flow_color,
            alpha=alpha,
            transform=proj,
            zorder=2.7,
        )
        ax.add_patch(fg)


def main() -> None:
    font_name = apply_academic_style(base_size=8.0)
    proj = ccrs.PlateCarree()

    # Map extent covering all 8 sections (112.4E to 142.5E, 14.4S to 1.1N) + key Pacific/Indian Ocean context
    extent = (103.5, 145.0, -16.5, 6.5)
    lon_b, lat_b, depth_m = load_bathymetry(extent)
    cmap, norm, levels = make_bathymetry_cmap()

    # Double-column AGU figure width (~183 mm = 7.20 in) with room for right colorbar
    fig = plt.figure(figsize=(7.20, 4.18), dpi=300)
    ax = fig.add_axes([0.068, 0.115, 0.835, 0.855], projection=proj)
    cax = fig.add_axes([0.916, 0.145, 0.016, 0.795])
    ax.set_extent(extent, crs=proj)

    # 1. Rasterized high-resolution ETOPO1 ocean bathymetry (keeps PDF lightweight & crisp at 600 DPI)
    mesh = ax.pcolormesh(
        lon_b,
        lat_b,
        depth_m,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=proj,
        rasterized=True,
        zorder=0.5,
    )

    # Subtle 200 m shelf-break contour to visually separate shallow shelves (Java/Torres) from deep passages
    ax.contour(
        lon_b,
        lat_b,
        np.nan_to_num(depth_m, nan=-10.0),
        levels=[200.0],
        colors=["#6E93B5"],
        linewidths=0.42,
        linestyles="-",
        alpha=0.65,
        transform=proj,
        zorder=1.0,
    )

    # 2. Vector 10m Natural Earth land & coastlines (unified with PALETTE)
    ax.add_feature(
        cfeature.LAND.with_scale("10m"),
        facecolor=PALETTE["land"],
        edgecolor="none",
        zorder=2.0,
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("10m"),
        edgecolor=PALETTE["coast"],
        linewidth=0.52,
        zorder=2.2,
    )

    # 3. Subtle graticule lines
    gl = ax.gridlines(
        crs=proj,
        draw_labels=False,
        xlocs=[105, 110, 115, 120, 125, 130, 135, 140, 145],
        ylocs=[-15, -10, -5, 0, 5],
        linewidth=0.40,
        color="#FFFFFF",
        alpha=0.45,
        linestyle="-",
        zorder=1.5,
    )

    # 4. Schematic major ITF pathways (Gordon et al., 2010; Section 2 text)
    # Western route: Mindanao/Celebes -> Makassar -> Flores/Lombok & Banda -> Ombai/Timor
    draw_curved_pathway(ax, [(124.2, 4.7), (120.2, 2.5)], proj, rad=0.18, lw=1.35)
    draw_curved_pathway(ax, [(119.4, 0.2), (118.2, -4.4)], proj, rad=0.08, lw=1.35)
    # Branch through Lombok into Indian Ocean
    draw_curved_pathway(ax, [(117.7, -5.2), (115.7, -9.9)], proj, rad=0.16, lw=1.15)
    # Continuation across Flores Sea to Banda Sea
    draw_curved_pathway(ax, [(118.6, -5.2), (124.2, -6.9)], proj, rad=0.14, lw=1.20)
    # Eastern pathways: Pacific -> Maluku & Halmahera -> Banda Sea
    draw_curved_pathway(ax, [(126.9, 3.6), (126.1, -1.8)], proj, rad=0.10, lw=1.10, ls="--")
    draw_curved_pathway(ax, [(131.0, 1.4), (129.3, -3.2)], proj, rad=0.15, lw=1.10, ls="--")
    # Exits through Ombai & Timor into Indian Ocean
    draw_curved_pathway(ax, [(124.4, -7.6), (121.6, -10.6)], proj, rad=0.14, lw=1.20)
    draw_curved_pathway(ax, [(128.2, -7.6), (123.3, -12.6)], proj, rad=-0.12, lw=1.35)

    # 5. Geographic labels: Oceans, Marginal Seas, and Major Landmasses
    NL = chr(10)
    sea_pe = [pe.withStroke(linewidth=1.8, foreground="#EEF6FC", alpha=0.80)]
    ocean_labels = [
        (136.8,  4.1, f"PACIFIC{NL}OCEAN", 7.6),
        (109.2, -9.2, f"INDIAN{NL}OCEAN", 7.6),
    ]
    for x, y, txt, fs in ocean_labels:
        ax.text(
            x, y, txt,
            transform=proj, ha="center", va="center",
            fontsize=fs, fontweight="bold", style="italic",
            color="#264E73", linespacing=1.15, alpha=0.92,
            path_effects=sea_pe, zorder=3.0,
        )

    sea_labels = [
        (108.5,  2.8, f"South China{NL}Sea"),
        (122.0,  3.6, "Sulawesi Sea"),
        (109.7, -4.9, "Java Sea"),
        (120.8, -7.2, "Flores Sea"),
        (128.8, -5.6, "Banda Sea"),
        (135.8, -9.5, "Arafura Sea"),
        (128.8, -12.8, "Timor Sea"),
    ]
    for x, y, txt in sea_labels:
        ax.text(
            x, y, txt,
            transform=proj, ha="center", va="center",
            fontsize=6.2, style="italic", color="#2D557A",
            linespacing=1.08, path_effects=sea_pe, zorder=3.0,
        )

    land_pe = [pe.withStroke(linewidth=1.6, foreground=PALETTE["land"], alpha=0.90)]
    island_labels = [
        (114.2,  0.5, "Borneo",    6.3, 0),
        (104.9, -2.8, "Sumatra",   6.0, -35),
        (109.8, -7.4, "Java",      6.1, -12),
        (120.4, -1.6, "Sulawesi",  6.0, 0),
        (138.2, -4.4, "New Guinea",6.2, -16),
        (133.8, -14.5,"Australia", 6.8, 0),
    ]
    for x, y, txt, fs, rot in island_labels:
        ax.text(
            x, y, txt,
            transform=proj, ha="center", va="center", rotation=rot,
            fontsize=fs, color="#4E5B6B", fontweight="normal",
            path_effects=land_pe, zorder=3.1,
        )

    # 6. Eight Transport Extraction Sections + Positive-Normal / Mean-Flow Vectors + Numbered Badges
    sec_color = "#B93829"       # High-contrast academic vermilion-crimson against blue bathymetry
    sec_dark = "#7F1D1D"
    pos_norm_color = "#B93829"  # Unit normal +n direction

    for sec in SECTIONS:
        # Compute unit tangent t and left unit normal n = (-t_y, t_x)
        dx = sec.lon2 - sec.lon1
        dy = sec.lat2 - sec.lat1
        seg_len = float(np.hypot(dx, dy))
        tx, ty = dx / seg_len, dy / seg_len
        # Positive transport points in the throughflow direction listed in Table A1.
        nx, ny = {"E": (1.0, 0.0), "W": (-1.0, 0.0), "N": (0.0, 1.0), "S": (0.0, -1.0)}[sec.pos_dir_symbol]

        mid_lon = 0.5 * (sec.lon1 + sec.lon2)
        mid_lat = 0.5 * (sec.lat1 + sec.lat2)

        # White casing + crisp section segment
        ax.plot(
            [sec.lon1, sec.lon2],
            [sec.lat1, sec.lat2],
            color="white",
            linewidth=3.5,
            solid_capstyle="round",
            transform=proj,
            zorder=5.0,
        )
        ax.plot(
            [sec.lon1, sec.lon2],
            [sec.lat1, sec.lat2],
            color=sec_color,
            linewidth=2.0,
            solid_capstyle="round",
            transform=proj,
            zorder=5.2,
        )

        # Oriented endpoints: open dot at endpoint 1, solid dot at endpoint 2
        ax.scatter(
            [sec.lon1, sec.lon2],
            [sec.lat1, sec.lat2],
            s=11,
            facecolor="white",
            edgecolor=sec_dark,
            linewidth=0.75,
            transform=proj,
            zorder=5.4,
        )

        # Unit normal (+n) short pointer from section midpoint showing positive Q convention (+E or +N)
        tip_lon = mid_lon + nx * sec.arrow_len_deg
        tip_lat = mid_lat + ny * sec.arrow_len_deg
        norm_halo = FancyArrowPatch(
            (mid_lon, mid_lat),
            (tip_lon, tip_lat),
            arrowstyle="-|>,head_length=3.6,head_width=2.2",
            linewidth=2.1,
            color="white",
            shrinkA=0,
            shrinkB=0,
            transform=proj,
            zorder=5.5,
        )
        ax.add_patch(norm_halo)
        norm_arrow = FancyArrowPatch(
            (mid_lon, mid_lat),
            (tip_lon, tip_lat),
            arrowstyle="-|>,head_length=3.6,head_width=2.2",
            linewidth=1.05,
            color=pos_norm_color,
            shrinkA=0,
            shrinkB=0,
            transform=proj,
            zorder=5.6,
        )
        ax.add_patch(norm_arrow)

        # Numbered circular callout badge
        ax.annotate(
            str(sec.idx),
            xy=(mid_lon, mid_lat),
            xycoords=proj._as_mpl_transform(ax),
            xytext=sec.badge_offset_pt,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=PALETTE["ink"],
            arrowprops={
                "arrowstyle": "-",
                "color": sec_dark,
                "lw": 0.55,
                "shrinkA": 0,
                "shrinkB": 1.5,
            },
            bbox={
                "boxstyle": "circle,pad=0.19",
                "facecolor": "white",
                "edgecolor": sec_color,
                "linewidth": 0.85,
            },
            zorder=7.0,
        )

    # 7. Clean Legend & Passage Index Card in lower-left (Indian Ocean open water: 104E-114.5E, 16.2S-10.3S)
    card_bg = FancyBboxPatch(
        (0.014, 0.024),
        0.400,
        0.245,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        transform=ax.transAxes,
        facecolor="white",
        edgecolor="#B8C4D4",
        linewidth=0.65,
        alpha=0.95,
        zorder=8.0,
    )
    ax.add_patch(card_bg)

    # Top row inside card: visual symbol key
    # Symbol 1: Section segment + normal arrow
    ax.plot([0.028, 0.060], [0.243, 0.243], color=sec_color, lw=2.0, solid_capstyle="round",
            transform=ax.transAxes, zorder=8.5)
    ax.scatter([0.028, 0.060], [0.243, 0.243], s=9, facecolor="white", edgecolor=sec_dark, lw=0.7,
               transform=ax.transAxes, zorder=8.6)
    leg_norm = FancyArrowPatch(
        (0.044, 0.243), (0.044, 0.264),
        arrowstyle="-|>,head_length=3.0,head_width=1.9",
        lw=0.95, color=pos_norm_color, transform=ax.transAxes, zorder=8.6,
    )
    ax.add_patch(leg_norm)
    ax.text(0.068, 0.245, "Section & positive direction", transform=ax.transAxes,
            ha="left", va="center", fontsize=6.2, fontweight="bold", color=PALETTE["ink"], zorder=8.6)

    # Symbol 2: ITF pathway arrow
    leg_itf = FancyArrowPatch(
        (0.272, 0.245), (0.310, 0.245),
        connectionstyle="arc3,rad=0.12",
        arrowstyle="-|>,head_length=3.5,head_width=2.1",
        lw=1.25, color="#1E6B7B", transform=ax.transAxes, zorder=8.6,
    )
    ax.add_patch(leg_itf)
    ax.text(0.316, 0.245, "ITF pathway", transform=ax.transAxes,
            ha="left", va="center", fontsize=6.2, fontweight="bold", color="#1E6B7B", zorder=8.6)

    # Thin divider line inside card
    ax.plot([0.024, 0.404], [0.216, 0.216], color="#DCE3EC", lw=0.55, transform=ax.transAxes, zorder=8.4)

    # Two-column passage table with positive normal convention (+E / +N)
    left_col = SECTIONS[:4]
    right_col = SECTIONS[4:]
    y_rows = [0.184, 0.138, 0.092, 0.046]

    for row_idx, y_pos in enumerate(y_rows):
        for col_idx, sec in enumerate((left_col[row_idx], right_col[row_idx])):
            x_base = 0.027 if col_idx == 0 else 0.222
            ax.text(
                x_base + 0.008, y_pos, str(sec.idx),
                transform=ax.transAxes, ha="center", va="center",
                fontsize=5.9, fontweight="bold", color=PALETTE["ink"],
                bbox={"boxstyle": "circle,pad=0.14", "facecolor": "white", "edgecolor": sec_color, "linewidth": 0.7},
                zorder=8.6,
            )
            ax.text(
                x_base + 0.024, y_pos, f"{sec.short_name} ({sec.pos_dir_symbol})",
                transform=ax.transAxes, ha="left", va="center",
                fontsize=6.15, color=PALETTE["ink"],
                zorder=8.6,
            )

    # 8. Axes ticks, degree formatting, and crisp spines
    xticks = [105, 110, 115, 120, 125, 130, 135, 140, 145]
    yticks = [-15, -10, -5, 0, 5]
    ax.set_xticks(xticks, crs=proj)
    ax.set_yticks(yticks, crs=proj)
    ax.set_xticklabels([fmt_lon(x) for x in xticks], fontsize=7.2)
    ax.set_yticklabels([fmt_lat(y) for y in yticks], fontsize=7.2)
    ax.set_xlabel("Longitude", fontsize=8.0, labelpad=4)
    ax.set_ylabel("Latitude", fontsize=8.0, labelpad=4)
    ax.tick_params(direction="out", length=2.8, width=0.65, colors=PALETTE["ink_mid"], top=True, right=True)
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["spine"])
        spine.set_linewidth(0.70)

    # 9. Vertical Bathymetry Colorbar
    cb = fig.colorbar(
        mesh,
        cax=cax,
        orientation="vertical",
        extend="max",
        ticks=[0, 50, 100, 200, 500, 1000, 2000, 3000, 4000, 5000, 6000],
    )
    cb.ax.invert_yaxis()  # Ocean surface (0 m) at top, abyssal depth (6000 m) at bottom
    cb.ax.tick_params(labelsize=6.6, length=2.4, width=0.55, colors=PALETTE["ink_mid"])
    cb.outline.set_edgecolor(PALETTE["spine"])
    cb.outline.set_linewidth(0.60)
    cb.set_label("Ocean depth (m)", fontsize=7.6, color=PALETTE["ink"], labelpad=5)

    # Export to staging directory
    export_figure(fig, "figure2_passage_sections", also_fig_png=False, dpi_preview=450)
    plt.close(fig)
    print(f"Exported Figure 1 (font={font_name}) to {OUT_FIG / 'figure2_passage_sections.pdf'}")


if __name__ == "__main__":
    main()
