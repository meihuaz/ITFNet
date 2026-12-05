"""Render Figure 3 from matched K <= 100 mask perturbation results."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Register Times New Roman from a Windows install when running under WSL/Linux.
for _font in Path("/mnt/c/Windows/Fonts").glob("times*.ttf"):
    font_manager.fontManager.addfont(str(_font))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "data"
FAMILIES = ("ssh_eof", "wind_stress", "sss_eof", "sst_eof")
LAGS = ("0:3", "3:7", "7:14", "14:30", "30:60")


def main():
    audit = json.loads((ROOT / "outputs/topk_sweep/K_le_100_selection_audit.json").read_text())
    records = audit["selected"]
    targets = [r["target"] for r in records]
    summary = list(csv.DictReader((RESULTS / "family_lag_ablation_summary.csv").open(encoding="utf-8")))
    lookup = {(r["target"], r["dimension"], r["category"]): r for r in summary}
    assert len(lookup) == 72
    arrays, counts = [], []
    for dimension, categories in (("source_family", FAMILIES), ("lag_window", LAGS)):
        effects = np.array([[float(lookup[t, dimension, c]["relative_delta_percent_mean"])
                             for c in categories] for t in targets])
        count = np.array([[int(lookup[t, dimension, c]["removed_edges"])
                           for c in categories] for t in targets])
        positive = np.maximum(effects, 0)
        total = positive.sum(axis=1, keepdims=True)
        shares = np.divide(100 * positive, total, out=np.full_like(positive, np.nan), where=total > 0)
        assert np.allclose(np.nansum(shares, axis=1)[total[:, 0] > 0], 100)
        arrays.append(shares)
        counts.append(count)
    for i, record in enumerate(records):
        assert record["K"] <= 100
        assert counts[0][i].sum() == counts[1][i].sum() == record["k"]
        assert all(abs(float(lookup[record["target"], "source_family", c]["full_mae_mean"])
                       - record["test_mae"]) < 2e-5 for c in FAMILIES)

    # AGU-style layout: full-page width (190 mm), Times New Roman, >= 7 pt text, panel labels (a)-(c).
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.direction": "out", "ytick.direction": "out",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(7.48, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=(0.75, 1.25), width_ratios=(4, 5),
                            left=.10, right=.985, top=.95, bottom=.175, hspace=.40, wspace=.06)
    barax = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    xpos = np.arange(8)
    topk = np.array([r["K"] for r in records])
    k = np.array([r["k"] for r in records])
    barax.bar(xpos, topk, width=.70, color="#D9E1EA", edgecolor="#9AA8B6",
              linewidth=.5, label="Initial selection size $K$")
    bars = barax.bar(xpos, k, width=.44, color="#3B6E9E", edgecolor="none",
                     label="Retained count $k$")
    for i, bar in enumerate(bars):
        barax.text(bar.get_x()+bar.get_width()/2, max(k[i], topk[i])+2.5,
                   f"{k[i]} ({k[i]/905:.1%})", ha="center", va="bottom", fontsize=7)
    labels = [t.capitalize() for t in targets]
    barax.set_xticks(xpos, labels)
    barax.tick_params(axis="x", length=0)
    barax.set_xlim(-.55, 7.55)
    barax.set_ylim(0, 118)
    barax.set_yticks([0, 25, 50, 75, 100])
    barax.set_ylabel("Number of dependencies")
    barax.grid(axis="y", color="#E3E7ED", linewidth=.5)
    barax.set_axisbelow(True)
    barax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.02),
                 handlelength=1.2, handleheight=.8, columnspacing=1.2, borderaxespad=0)
    names = [("SSH", "Wind", "SSS", "SST"), ("1–3", "4–7", "8–14", "15–30", "31–60")]
    xlabels = ["Environmental variable family", "Lag window (days)"]
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#E5E5E5")
    for ax, values, names_, xlabel in zip(axes, arrays, names, xlabels):
        im = ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(names_)), names_)
        ax.set_yticks(range(8), labels)
        ax.set_xticks(np.arange(-.5, len(names_)), minor=True)
        ax.set_yticks(np.arange(-.5, 8), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.0)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(xlabel, labelpad=4)
        for i in range(8):
            for j in range(values.shape[1]):
                value = values[i, j]
                if np.isnan(value):
                    text, color = "—", "#6B7280"
                elif value < .05:
                    text, color = "0.0", "#9CA3AF"
                else:
                    text, color = f"{value:.1f}", "white" if value >= 55 else "#1F2937"
                ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)
    axes[1].tick_params(axis="y", labelleft=False)
    for ax, letter in zip((barax, *axes), "abc"):
        ax.text(0, 1.03, f"({letter})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=9, fontweight="bold")
    cax = fig.add_axes([.30, .068, .50, .015])
    colorbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 20, 40, 60, 80, 100])
    colorbar.outline.set_linewidth(.5)
    colorbar.ax.tick_params(length=2, width=.5)
    colorbar.set_label("Contribution share within passage (%)", labelpad=3)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "figure3_dependency_patterns_K_le_100.pdf", dpi=400, facecolor="white")
    plt.close(fig)
    metadata = {"selected_top_k": {r["target"]:r["K"] for r in records},
                "retained_counts": {r["target"]:r["k"] for r in records},
                "family_categories": list(FAMILIES), "lag_categories": list(LAGS),
                "lag_display": list(names[1]), "family_shares": arrays[0].tolist(),
                "lag_shares": arrays[1].tolist(), "family_counts": counts[0].tolist(),
                "lag_counts": counts[1].tolist(), "normalization": "mean relative delta MAE across paired seeds, clip negative means, normalize within passage and dimension"}
    print("Exported Figure 3.")


if __name__ == "__main__":
    main()
