"""Self-contained Matplotlib generator for Figure 5 (Layered Physical Diagnostics across Eight ITF Passages)."""
from __future__ import annotations
import csv, json, math
from datetime import date, timedelta
from pathlib import Path
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

PASSAGES = [
    ("java", "Java", "Wind"),
    ("torres", "Torres", "Wind"),
    ("makassar", "Makassar", "Mixed"),
    ("timor", "Timor", "Mixed"),
    ("maluku", "Maluku", "SSH"),
    ("halmahera", "Halmahera", "SSH"),
    ("ombai", "Ombai", "SSH"),
    ("lombok", "Lombok", "SSH"),
]

LAYERS = [
    ("0_100", "0\u2013100"),
    ("100_300", "100\u2013300"),
    ("300_500", "300\u2013500"),
    ("500_1000", "500\u20131k"),
    ("1000_1500", "1k\u20131.5k"),
    ("1500_2000", "1.5k\u20132k"),
    ("2000_bottom", ">2k"),
    ("full", "Full"),
]

GEO_SIGN = {
    "java": 1.0,
    "torres": 1.0,
    "makassar": -1.0,
    "timor": 1.0,
    "maluku": -1.0,
    "halmahera": 1.0,
    "ombai": 1.0,
    "lombok": 1.0,
}


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def _compute_ssh_strait_upper_vs_full_wind(cov: dict) -> dict[str, dict]:
    """Compute zero-lag local along-channel wind vs. 0-100m and Full-depth Qnormal correlations
    (2022-01-01..2024-12-15, n=1080) for the four SSH-dominant passages using the 1993-2019 31-day circular climatology."""
    sa_root = ROOT / "strait_analyses"
    axes = json.loads((sa_root / "axis_pressure_20261111/axes.json").read_text(encoding="utf-8"))

    def load_wind_cols(rel_path: str, cols: list[str]) -> dict[str, dict[str, float]]:
        out = {c: {} for c in cols}
        with (sa_root / rel_path).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                d = row.get("date") or row.get("")
                if d and "2022-01-01" <= d <= "2024-12-15":
                    for c in cols:
                        if row.get(c, "") != "":
                            out[c][d] = float(row[c])
        return out

    maw = load_wind_cols("maluku_dynamics/data/daily_anomalies.csv", ["tauy_local"])
    hw = load_wind_cols("halmahera_dynamics/data/daily_anomalies.csv", ["taux_local", "tauy_local"])
    ow = load_wind_cols("ombai_dynamics/data/daily_anomalies.csv", ["westward_wind", "northward_wind"])
    lw = load_wind_cols("lombok_timor_dynamics/data/physical_anomalies.csv", ["taux_lombok_local", "tauy_lombok_local"])

    wind_fn = {
        "maluku": lambda d: maw["tauy_local"][d],
        "halmahera": lambda d: axes["halmahera"]["axis_east_north"][0] * hw["taux_local"][d]
        + axes["halmahera"]["axis_east_north"][1] * hw["tauy_local"][d],
        "ombai": lambda d: axes["ombai"]["axis_east_north"][0] * (-ow["westward_wind"][d])
        + axes["ombai"]["axis_east_north"][1] * ow["northward_wind"][d],
        "lombok": lambda d: axes["lombok"]["axis_east_north"][0] * lw["taux_lombok_local"][d]
        + axes["lombok"]["axis_east_north"][1] * lw["tauy_lombok_local"][d],
    }

    d0 = date(2001, 1, 1)
    mds = [(d0 + timedelta(days=k)).strftime("%m-%d") for k in range(365)]

    out_ssh: dict[str, dict] = {}
    for s in ("maluku", "halmahera", "ombai", "lombok"):
        raw_fp = sa_root / f"axis_pressure_20261111/data/{s}_raw.csv"
        qcols = ["Qnormal_0_100", "Qnormal_full"]
        by_md: dict[str, list[dict[str, float]]] = {}
        all_rows: list[tuple[str, dict[str, float]]] = []
        with raw_fp.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            first = next(reader)
            present = [c for c in qcols if c in first and first[c] != ""]
            for row in [first] + list(reader):
                d = row.get("date") or row.get("")
                vals = {c: float(row[c]) for c in present}
                all_rows.append((d, vals))
                yr = int(d[:4])
                if 1993 <= yr <= 2019 and d[5:] != "02-29":
                    by_md.setdefault(d[5:], []).append(vals)

        clim_raw = {md: {c: sum(v[c] for v in by_md[md]) / len(by_md[md]) for c in present} for md in mds}
        clim_sm = {
            md: {c: sum(clim_raw[mds[(idx + off) % 365]][c] for off in range(-15, 16)) / 31.0 for c in present}
            for idx, md in enumerate(mds)
        }
        clim_sm["02-29"] = {c: 0.5 * (clim_sm["02-28"][c] + clim_sm["03-01"][c]) for c in present}

        q_anom: dict[str, dict[str, float]] = {c: {} for c in present}
        test_dates: list[str] = []
        for d, vals in all_rows:
            if "2022-01-01" <= d <= "2024-12-15":
                test_dates.append(d)
                md = d[5:]
                for c in present:
                    q_anom[c][d] = vals[c] - clim_sm[md][c]

        w_series = [wind_fn[s](d) for d in test_dates]
        r_0_100 = pearson_r(w_series, [q_anom["Qnormal_0_100"][d] for d in test_dates])
        r_full = pearson_r(w_series, [q_anom["Qnormal_full"][d] for d in test_dates])
        out_ssh[s] = {
            "r_0_100": r_0_100,
            "r_full": r_full,
            "full_valid": cov[(s, "full")]["coverage"] >= 0.50,
            "full_coverage": cov[(s, "full")]["coverage"],
        }
    return out_ssh


def load_verified_data() -> dict:
    cov = {}
    with (ROOT / "strait_analyses/axis_pressure_20261111/data/all_coverage.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cov[(r["strait"], r["layer"])] = {
                "area": float(r["area_m2"]),
                "orig_area": float(r["original_area_m2"]),
                "coverage": float(r["coverage"]),
            }

    corr = {}
    with (ROOT / "strait_analyses/axis_pressure_20261111/data/all_correlations.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            corr[(r["strait"], r["layer"], r["direction"], r["target"])] = {
                "r0": float(r["r0"]),
                "q0": float(r["q0_all"]),
                "peak_lag": int(r["peak_lag"]),
                "peak_r": float(r["peak_r"]),
            }

    panel_cross = {}
    panel_along = {}
    for s_key, _, _ in PASSAGES:
        panel_cross[s_key] = {}
        panel_along[s_key] = {}
        for l_key, _ in LAYERS:
            cinfo = cov[(s_key, l_key)]
            if cinfo["orig_area"] <= 0.0:
                panel_cross[s_key][l_key] = {"status": "seafloor", "r": None, "coverage": 0.0}
                panel_along[s_key][l_key] = {"status": "seafloor", "r": None, "coverage": 0.0}
                continue
            status = "valid" if cinfo["coverage"] >= 0.50 else "low_cov"
            rc = GEO_SIGN[s_key] * corr[(s_key, l_key, "cross_left", "Qnormal")]["r0"]
            ra = corr[(s_key, l_key, "along", "dQnormal_pressure_force")]["r0"]
            panel_cross[s_key][l_key] = {"status": status, "r": rc, "coverage": cinfo["coverage"]}
            panel_along[s_key][l_key] = {"status": status, "r": ra, "coverage": cinfo["coverage"]}

    mak_wind = {}
    with (ROOT / "strait_analyses/makassar_dynamics/wind_layers_20261106/tables/wind_transport.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["driver"] == "local_south" and r["response"] == "Q":
                mak_wind[r["layer"]] = {"r0": float(r["r0"]), "peak_r": float(r["peak_r"]), "peak_lag": int(r["peak_lag"])}

    tim_wind = {}
    with (ROOT / "strait_analyses/timor_wind_layers_20261106/tables/wind_vs_transport.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["driver"] == "local_west_stress" and r["response"] == "Q":
                tim_wind[r["layer"]] = {"r0": float(r["r0"]), "peak_r": float(r["peak_r"]), "peak_lag": int(r["peak_lag"])}

    ssh_wind = _compute_ssh_strait_upper_vs_full_wind(cov)

    # Unified 8-passage Upper-layer (0-100 m) vs. Full-depth wind summary
    wind_summary = {
        "java": {"r_0_100": 0.666, "r_full": 0.666, "shallow_single_layer": True, "full_valid": True, "extra": None},
        "torres": {"r_0_100": 0.791, "r_full": 0.791, "shallow_single_layer": True, "full_valid": True, "extra": None},
        "makassar": {
            "r_0_100": 0.452,
            "r_full": mak_wind["full"]["r0"],
            "shallow_single_layer": False,
            "full_valid": True,
            "extra": {"val": 0.588, "kind": "mak_lead2", "label": "2-d lead"},
        },
        "timor": {
            "r_0_100": 0.648,
            "r_full": tim_wind["full"]["r0"],
            "shallow_single_layer": False,
            "full_valid": True,
            "extra": {"val": tim_wind["0_100"]["r0"], "kind": "tim_west", "label": "geo. west"},
        },
        "maluku": {**ssh_wind["maluku"], "shallow_single_layer": False, "extra": None},
        "halmahera": {**ssh_wind["halmahera"], "shallow_single_layer": False, "extra": None},
        "ombai": {**ssh_wind["ombai"], "shallow_single_layer": False, "extra": None},
        "lombok": {**ssh_wind["lombok"], "shallow_single_layer": False, "extra": None},
    }

    timor_comp = {}
    with (ROOT / "strait_analyses/timor_coriolis_20261115/results/balance_metrics.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["comparison"] == "ppt_along_projected_vs_normal":
                timor_comp[r["layer"]] = {
                    "coverage": float(r["coverage"]),
                    "r_PC": float(r["r_P_C"]),
                    "r_P_dQ": float(r["r_P_dQ"]),
                    "r_PCsum_dQ": float(r["r_PplusC_dQ"]),
                    "sd_ratio": float(r["std_sum_over_P"]),
                }
    ci_rows = {}
    with (ROOT / "strait_analyses/timor_coriolis_20261115/results/full_depth_block_bootstrap_95ci.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["comparison"] == "ppt_along_projected_vs_normal":
                ci_rows[r[""]] = r
    ci_full = {
        "r(P+C, dQ)": (float(ci_rows["0.025"]["r_PplusC_dQ"]), float(ci_rows["0.975"]["r_PplusC_dQ"])),
        "r(P, C)": (float(ci_rows["0.025"]["r_P_C"]), float(ci_rows["0.975"]["r_P_C"])),
    }

    return {
        "panel_a_along_increment": panel_along,
        "panel_b_cross_pressure": panel_cross,
        "panel_c_wind_summary": wind_summary,
        "panel_d_timor_coriolis": {"layers": timor_comp, "full_ci95": ci_full},
    }

def build_diverging_cmap() -> mpl.colors.LinearSegmentedColormap:
    # Matches Figure 3 & Figure 4 Matplotlib 'Blues' for [0, 1], with muted warm-stone for [-0.2, 0]
    stops = [
        (0.0000, "#DEC8C4"),
        (0.1667, "#F7FBFF"),
        (0.3750, "#C6DBEF"),
        (0.5833, "#6BAED6"),
        (0.7917, "#2171B5"),
        (1.0000, "#08306B"),
    ]
    return mpl.colors.LinearSegmentedColormap.from_list("itf_blues_ext", stops, N=256)


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    data = load_verified_data()
    (HERE / "data/figure5_source_data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    cmap = build_diverging_cmap()
    norm = mpl.colors.Normalize(vmin=-0.2, vmax=1.0)

    fig = plt.figure(figsize=(7.67, 7.05), dpi=300)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.05, 1.0],
        hspace=0.55,
        wspace=0.28,
        left=0.11,
        right=0.97,
        top=0.92,
        bottom=0.09,
    )

    # Panels (a) and (b)
    for col_idx, (pkey, title_str) in enumerate(
        [
            ("panel_a_along_increment", r"(a) Along-channel forcing vs. increment: $r(\Delta Q_p,\,\Delta Q)$"),
            ("panel_b_cross_pressure", r"(b) Cross-channel pressure state: $r(-\mathrm{sgn}(f)G_n,\,Q)$"),
        ]
    ):
        ax = fig.add_subplot(gs[0, col_idx])
        mat = data[pkey]
        ax.set_xlim(0, 8.25)
        ax.set_ylim(8, 0)
        ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.75])
        ax.set_xticklabels([d for _, d in LAYERS], rotation=32, ha="right", fontsize=7.0)
        ax.set_yticks(np.arange(8) + 0.5)
        ax.set_yticklabels([p[1] for p in PASSAGES] if col_idx == 0 else [], fontsize=7.8)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for i, (s_key, _, _) in enumerate(PASSAGES):
            for j, (l_key, _) in enumerate(LAYERS):
                x = j if j < 7 else 7.25
                w = 1.0
                entry = mat[s_key][l_key]
                st, val = entry["status"], entry["r"]
                if st == "seafloor":
                    ax.add_patch(mpatches.Rectangle((x, i), w, 1, facecolor="#E5E7EB", edgecolor="white", lw=0.6))
                    ax.text(x + 0.5, i + 0.5, "\u2013", ha="center", va="center", fontsize=7.5, color="#7B8794")
                elif st == "low_cov":
                    ax.add_patch(
                        mpatches.Rectangle(
                            (x, i), w, 1, facecolor="#EEF2F6", edgecolor="#B4C0CC", hatch="////", lw=0.5
                        )
                    )
                    ax.text(
                        x + 0.5, i + 0.5, f"{val:.2f}", ha="center", va="center", fontsize=6.6, style="italic", color="#5B6777"
                    )
                else:
                    ax.add_patch(mpatches.Rectangle((x, i), w, 1, facecolor=cmap(norm(val)), edgecolor="white", lw=0.6))
                    tcol = "white" if val >= 0.54 else "#172033"
                    fw = "bold" if (j == 7 or abs(val) >= 0.70) else "normal"
                    ax.text(x + 0.5, i + 0.5, f"{val:.2f}", ha="center", va="center", fontsize=6.8, fontweight=fw, color=tcol)

        for r_div in (2, 4):
            ax.plot([0, 7], [r_div, r_div], color="#20313D", lw=0.9)
            ax.plot([7.25, 8.25], [r_div, r_div], color="#20313D", lw=0.9)
        ax.add_patch(mpatches.Rectangle((0, 0), 7, 8, fill=False, edgecolor="#334155", lw=0.8))
        ax.add_patch(mpatches.Rectangle((7.25, 0), 1, 8, fill=False, edgecolor="#334155", lw=0.8))
        ax.set_xlabel("Depth layer (m)", fontsize=7.8, labelpad=4)
        ax.set_title(title_str, loc="left", fontsize=8.6, fontweight="bold", pad=8)

    # Colorbar
    cax = fig.add_axes([0.14, 0.480, 0.34, 0.014])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=6.8)
    cb.set_label("Pearson correlation $r$ (2022\u20132024 daily anomalies)", fontsize=7.2, labelpad=2)

    # Panel (c): 8-passage Upper-layer (0-100 m) vs. Full-depth wind comparison
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    wsum = data["panel_c_wind_summary"]
    y_c = np.arange(8, dtype=float)
    r_up = [wsum[s]["r_0_100"] for s, _, _ in PASSAGES]
    r_fl = [wsum[s]["r_full"] for s, _, _ in PASSAGES]

    ax_c.axvline(0.0, color="#64748B", lw=0.75)
    for r_div in (1.5, 3.5):
        ax_c.axhline(r_div, color="#CBD5E1", lw=0.7, ls="--")

    ax_c.barh(y_c - 0.15, r_up, height=0.26, color="#3F78A8", edgecolor="#234A69", lw=0.5, label="0\u2013100 m layer")
    ax_c.barh(y_c + 0.15, r_fl, height=0.26, color="#DCE3EA", edgecolor="#AAB5C0", lw=0.5, label="Full depth")
    ax_c.plot(wsum["makassar"]["extra"]["val"], 2 - 0.15, "o", mfc="white", mec="#234A69", ms=4.5, label="Makassar 2-d lead")
    ax_c.plot(wsum["timor"]["extra"]["val"], 3 - 0.15, "D", mfc="white", mec="#234A69", ms=4.3, label="Timor geo. west")

    ax_c.set_ylim(7.6, -0.6)
    ax_c.set_xlim(-0.28, 1.12)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([p[1] for p in PASSAGES], fontsize=7.5)
    ax_c.set_xlabel("Wind\u2013transport correlation $r(\\tau,\\,Q)$", fontsize=7.8)
    ax_c.set_title(r"(c) Upper-layer vs. full-depth wind coupling: $r(\tau,\,Q)$", loc="left", fontsize=8.6, fontweight="bold", pad=8)
    ax_c.grid(axis="x", color="#D8DEE8", lw=0.5)
    ax_c.legend(loc="lower right", fontsize=6.0, frameon=True, edgecolor="#D8DEE8")

    # Panel (d): Timor pressure-Coriolis compensation
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    cdata = data["panel_d_timor_coriolis"]
    lkeys_d = ["0_100", "100_300", "300_500", "500_1000", "1000_1500", "1500_2000", "full"]
    ylabels_d = ["0\u2013100", "100\u2013300", "300\u2013500", "500\u20131000", "1000\u20131500", "1500\u20132000", "Full depth"]
    y_d = np.array([0, 1, 2, 3, 4, 5, 6.35])
    rp = [cdata["layers"][k]["r_P_dQ"] for k in lkeys_d]
    rpc = [cdata["layers"][k]["r_PCsum_dQ"] for k in lkeys_d]

    ax_d.axvline(0.0, color="#64748B", lw=0.75)
    ax_d.axhline(5.68, color="#CBD5E1", lw=0.7, ls="--")
    ax_d.barh(y_d - 0.14, rp, height=0.25, color="#DCE3EA", edgecolor="#AAB5C0", lw=0.5, label=r"Pressure only ($\Delta Q_p$)")
    ax_d.barh(y_d + 0.14, rpc, height=0.25, color="#3F78A8", edgecolor="#234A69", lw=0.5, label=r"Pressure + Coriolis ($\Delta Q_p + \Delta Q_C$)")

    ci_lo, ci_hi = cdata["full_ci95"]["r(P+C, dQ)"]
    ax_d.errorbar(rpc[-1], y_d[-1] + 0.14, xerr=[[rpc[-1] - ci_lo], [ci_hi - rpc[-1]]], fmt="none", ecolor="#172033", elinewidth=1.0, capsize=2.5)

    ax_d.set_ylim(6.95, -0.55)
    ax_d.set_xlim(-0.04, 1.00)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(ylabels_d, fontsize=7.0)
    ax_d.set_xlabel(r"Correlation with daily increment $\Delta Q$", fontsize=7.8)
    ax_d.set_title("(d) Timor pressure\u2013Coriolis compensation", loc="left", fontsize=8.6, fontweight="bold", pad=8)
    ax_d.grid(axis="x", color="#D8DEE8", lw=0.5)
    ax_d.legend(loc="upper right", fontsize=6.2, frameon=True, edgecolor="#D8DEE8")

    out_pdf = HERE / "figures/figure5_layered_diagnostics.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
