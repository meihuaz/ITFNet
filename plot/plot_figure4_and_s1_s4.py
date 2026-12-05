"""Regional contribution maps combining the approved high-contrast Blues color scheme with the compact horizontal layout."""
from pathlib import Path
import sys, json, string
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager
import contourpy
from scipy.ndimage import distance_transform_edt

# Register Times New Roman from a Windows install when running under WSL/Linux.
for _font in Path('/mnt/c/Windows/Fonts').glob('times*.ttf'):
    font_manager.fontManager.addfont(str(_font))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 7,
    'axes.titlesize': 7,
    'axes.labelsize': 7,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'axes.linewidth': 0.55,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'savefig.dpi': 600,
})

LABEL = np.load(ROOT / 'dataset/EOF/ssh_glorys/features/region_label_map.npy')
COORD = ROOT / 'dataset/map_coordinates'
LAT = np.load(COORD / 'lat.npy')
LON = np.load(COORD / 'lon.npy')
assert LABEL.shape == (len(LAT), len(LON)) and np.all(np.diff(LAT) > 0) and np.all(np.diff(LON) > 0)
BOUNDS = json.loads((ROOT / 'dataset/EOF/windstress_era5/features/SSW_ERA5_EOF_fit_metadata.json').read_text())['region_bounds']
COLUMNS = ('SSH', 'Wind', 'SSS', 'SST')
ORDER = ('java', 'makassar', 'maluku', 'halmahera', 'torres', 'timor', 'ombai', 'lombok')
NAMES = {
    'java': 'Java', 'makassar': 'Makassar', 'maluku': 'Maluku', 'halmahera': 'Halmahera',
    'torres': 'Torres', 'timor': 'Timor', 'ombai': 'Ombai', 'lombok': 'Lombok',
}

# Approved color specification: Blues over [1e-10, vmax], #f2f2f2 zero-ocean, white land, slate region borders
CMAP = plt.get_cmap('Blues').copy()
CMAP.set_under('#f2f2f2')
CMAP.set_bad('white')

LONFMT = FuncFormatter(lambda v, _: f'{v:.0f}\N{DEGREE SIGN}E')
LATFMT = FuncFormatter(lambda v, _: '0\N{DEGREE SIGN}' if v == 0 else f'{abs(v):.0f}\N{DEGREE SIGN}{"N" if v > 0 else "S"}')
XX, YY = np.meshgrid(LON, LAT)

POSITIONS = {}
for k in range(1, 10):
    dist = distance_transform_edt(np.pad(LABEL == k, 1))[1:-1, 1:-1]
    iy, ix = np.unravel_index(np.argmax(dist), dist.shape)
    POSITIONS[f'R{k}'] = (LON[ix], LAT[iy])
POSITIONS['R5'] = (119.3, 6.8)
POSITIONS['R6'] = (124.1, 4.3)

REGION_LINES = []
stepx = float(np.diff(LON).mean())
stepy = float(np.diff(LAT).mean())
y, x = np.where((LABEL[:, :-1] > 0) & (LABEL[:, 1:] > 0) & (LABEL[:, :-1] != LABEL[:, 1:]))
for iy, ix in zip(y, x):
    edge = LON[ix] + stepx / 2
    REGION_LINES.append([(edge, LAT[iy] - stepy / 2), (edge, LAT[iy] + stepy / 2)])
y, x = np.where((LABEL[:-1, :] > 0) & (LABEL[1:, :] > 0) & (LABEL[:-1, :] != LABEL[1:, :]))
for iy, ix in zip(y, x):
    edge = LAT[iy] + stepy / 2
    REGION_LINES.append([(LON[ix] - stepx / 2, edge), (LON[ix] + stepx / 2, edge)])

COAST = [seg for seg in contourpy.contour_generator(LON, LAT, (LABEL > 0).astype(float)).lines(.5)
         if np.hypot(*np.diff(seg, axis=0).T).sum() > 4.0]

WPOS = {
    'W1': (105.5, 4.5), 'W2': (120.0, 5.5), 'W3': (134.0, 5.5),
    'W4': (106.0, -10.0), 'W5': (120.0, -10.0), 'W6': (134.0, -10.0),
}


def map_panel(ax, target, group, scores, detail, norm):
    field = np.full(LABEL.shape, np.nan)
    regions = list(BOUNDS) if group == 'Wind' else [f'R{k}' for k in range(1, 10)]
    for reg in regions:
        value = scores.get((target, group, reg), 0.)
        if group == 'Wind':
            x0, x1, y0, y1 = BOUNDS[reg]
            mask = (XX >= x0) & (XX < x1 if x1 < 140 else XX <= x1) & (YY >= y0) & (YY < y1 if y1 < 10 else YY <= y1) & (LABEL > 0)
        else:
            mask = LABEL == int(reg[1:])
        field[mask] = value if value > 0 else -1.0
    mesh = ax.pcolormesh(LON, LAT, field, cmap=CMAP, norm=norm, shading='auto', rasterized=True)
    # Crisp slate region boundaries matching the approved color contrast
    if group == 'Wind':
        lines = [[(113, -15), (113, 10)], [(127, -15), (127, 10)], [(100, -2), (140, -2)]]
        ax.add_collection(LineCollection(lines, colors='#475569', linewidths=0.65, rasterized=True))
    else:
        ax.add_collection(LineCollection(REGION_LINES, colors='#334155', linewidths=0.38, rasterized=True))
    ax.add_collection(LineCollection(COAST, colors='#9ca3af', linewidths=0.30))

    for reg in regions:
        value = scores.get((target, group, reg), 0.)
        if value <= 0:
            continue  # label only regions with a positive contribution (previous clean layout)
        value_label = f'{value:.1f}' if value >= 0.05 else '<0.1'
        label = reg + ('\n' + value_label if detail and value > 0 else '')
        pos = WPOS[reg] if group == 'Wind' else POSITIONS[reg]
        txt_col = 'white' if value >= 0.68 * norm.vmax else '#172033'
        ax.text(*pos, label, ha='center', va='center', fontsize=6.4 if detail else 5.4,
                fontweight='bold' if value >= 0.68 * norm.vmax else 'normal',
                color=txt_col, linespacing=1.45, zorder=4)

    ax.set(xlim=(100, 140), ylim=(-15, 10), xticks=[105, 120, 135], yticks=[-10, 0, 10])
    ax.set_aspect('equal', adjustable='box')
    ax.tick_params(length=2, width=.5, pad=1.5, colors='#334155', direction='out')
    for spine in ax.spines.values():
        spine.set_edgecolor('#475569')
        spine.set_linewidth(0.55)
    ax.xaxis.set_major_formatter(LONFMT)
    ax.yaxis.set_major_formatter(LATFMT)
    return mesh


def draw(name, targets, detail, vmax, ticks):
    norm = Normalize(vmin=1e-10, vmax=vmax)
    if detail:
        rows, cols = 4, 2
        size = (5.45, 7.0)
    else:
        rows, cols = 3, 4
        size = (5.45, 3.35)
    specs = [(t, g) for t in targets for g in COLUMNS]
    fig, axs = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.subplots_adjust(left=.115, right=.985, bottom=.175 if not detail else .085,
                        top=.935 if not detail else .965, wspace=.08 if not detail else .10,
                        hspace=.20 if not detail else .26)
    for i, (ax, (t, g)) in enumerate(zip(axs.flat, specs)):
        im = map_panel(ax, t, g, SCORES, detail, norm)
        group = 'Wind stress' if g == 'Wind' else g
        ax.set_title(f'({string.ascii_lowercase[i]})', loc='left', fontsize=7, fontweight='bold', pad=3)
        r, c = divmod(i, cols)
        if detail:
            ax.set_title(f'{NAMES[t]} \N{EN DASH} {group}', loc='center', fontsize=7, pad=3)
        elif r == 0:
            ax.set_title(group, loc='center', fontsize=7, pad=3)
        if c == 0 and not detail:
            ax.set_ylabel(NAMES[t], fontsize=7.5, fontweight='bold', labelpad=3)
        if c != 0:
            ax.tick_params(labelleft=False)
        if r != rows - 1:
            ax.tick_params(labelbottom=False)
    cbax = fig.add_axes([.25, .04 if detail else .095, .55, .014 if detail else .025])
    cb = fig.colorbar(im, cax=cbax, orientation='horizontal', ticks=ticks)
    cb.outline.set_edgecolor('#475569')
    cb.outline.set_linewidth(0.55)
    cb.ax.tick_params(labelsize=6, pad=1, length=2, colors='#334155')
    cb.set_label('Normalized regional contribution (%)', fontsize=7, labelpad=2)
    fig.canvas.draw()
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)


def main():
    global SCORES
    df = pd.read_csv(HERE / 'data/region_ablation_summary.csv')
    assert set(df.target) == set(ORDER) and (df.n_seeds == 5).all()
    assert np.isfinite(df.normalized_contribution_percent).all()
    assert np.allclose(df.groupby('target').normalized_contribution_percent.sum(), 100)
    SCORES = {(r.target, r.source_group, r.region): r.normalized_contribution_percent for r in df.itertuples()}

    fig4_targets = ('java', 'ombai', 'makassar')
    vmax_fig4 = max(v for (t, _, _), v in SCORES.items() if t in fig4_targets)
    draw('figure4_final_regions', fig4_targets, False, vmax=vmax_fig4, ticks=list(range(0, int(vmax_fig4) + 1, 10)))

    vmax_all = max(SCORES.values())
    for i in range(4):
        draw(f'appendix_B{i + 1}_regions', ORDER[2 * i:2 * i + 2], True, vmax=vmax_all, ticks=list(range(0, int(vmax_all) + 1, 10)))
    print('Five figure sets exported')


if __name__ == '__main__':
    main()
