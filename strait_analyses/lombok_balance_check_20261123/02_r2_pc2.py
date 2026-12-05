"""Lombok: what the model's R2 SSH features represent and how they lead transport.

Tests (2022-01-01..2024-12-15 unless noted; Q = southward full-depth transport anomaly, original section):
1. R2 area-mean SSH vs Q, and the retained R2 EOF features (stable edges, K=30) vs Q, by lead and by year.
2. Spatial loading of R2-PC2 (cm per training SD) in 2.5-degree boxes and at named sites.
3. Lead of R2-PC2 tendency over the daily transport increment dQ.
4. Band-pass (3-20 d, 20-90 d) lead-lag chain: coastal SSH (Java -> Bali -> Sumba), PC2, cross-strait tilt, Q.
5. Linear persistence baseline: does lagged PC2 add skill to Q(t-1)? Fit 1993-2019, test 2022-2024.
6. Circular-shift p-values (shifts within +-29 d excluded, 1999 shifts) for the main same-day correlations.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

SA = Path(__file__).resolve().parents[1]
PROJ = SA.parent
OUT = Path(__file__).parent
T0, T1 = "2022-01-01", "2024-12-15"

an = pd.read_csv(SA / "lombok_timor_dynamics/data/physical_anomalies.csv", parse_dates=["date"]).set_index("date")
eof = pd.read_csv(PROJ / "dataset/EOF/ssh_glorys/features/SSH_GLORYS_EOF_features_100E-140E_15S-10N.csv",
                  index_col=0, parse_dates=True)
raw = pd.read_csv(SA / "ombai_fig4_alignment/data/daily_raw.csv", parse_dates=["date"]).set_index("date")
edges = pd.read_csv(PROJ / "outputs/topk_sweep/lombok/top30/stable_gradient_causal_edges_val_lombok.csv")
load = np.load(SA / "lombok_timor_dynamics/timor_revised/data/eof_loadings_one_training_sd_cm.npz")


def anom(s):
    """Train-period (1993-2019) calendar-day climatology, 31-day circular smoothing."""
    tr = s.loc[:"2019-12-31"]
    c = tr.groupby(tr.index.strftime("%m-%d")).mean()
    c = pd.Series(np.convolve(np.r_[c.values[-15:], c.values, c.values[:15]], np.ones(31) / 31, "valid"), index=c.index)
    return s - c.reindex(s.index.strftime("%m-%d")).values


def shift_p(x, y, n=1999, excl=29, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    r0 = np.corrcoef(x, y)[0, 1]
    rng = np.random.default_rng(seed)
    ks = rng.integers(excl + 1, len(x) - excl, n)
    rs = np.array([np.corrcoef(np.roll(x, k), y)[0, 1] for k in ks])
    return float(r0), float((1 + (np.abs(rs) >= abs(r0)).sum()) / (n + 1))


res = {}
q = an["lombok"]
ret = edges[(edges.stable_selected) & edges.source.str.startswith("ssh_cluster_2_")]
res["retained_R2_edges"] = ret[["source", "lag_label", "rank_mean", "grad_norm_mean"]].to_dict("records")

# 1. R2 mean and retained PCs
feat = {"R2_mean": anom(raw["glorys_R2"])}
for c in sorted(ret.source.str.replace("ssh_", "").unique()):
    feat[c] = anom(eof[c])
d = pd.DataFrame(feat).join(q.rename("Q"), how="inner").loc[T0:T1]
res["feature_vs_Q"] = {}
for c in feat:
    r0, p = shift_p(d[c], d.Q)
    res["feature_vs_Q"][c] = {
        "r0": r0, "p_shift": p,
        "lead_r": {k: float(d.Q.corr(d[c].shift(k))) for k in range(0, 8)},
        "yearly_r0": {y: float(d[d.index.year == y].Q.corr(d[d.index.year == y][c])) for y in (2022, 2023, 2024)},
    }

# 2. PC2 loading
lat, lon, lab = load["lat"], load["lon"], load["labels"]
LA, LO = np.meshgrid(lat, lon, indexing="ij")
m = lab == 2
L = load["cluster_2_pc2"]
sites = {"west_Sumatra_100-103E_5-2S": (100, 103, -5, -2), "south_Java_coast_110-112E_10-9S": (110, 112, -10, -9),
         "south_Bali_coast_114-116E_10-9S": (114, 116, -10, -9), "Lombok_south_exit": (115.4, 116.4, -9.75, -8.75),
         "open_ocean_100-110E_15-12S": (100, 110, -15, -12), "open_ocean_110-120E_15-12S": (110, 120, -15, -12)}
res["pc2_loading_cm"] = {k: float(np.nanmean(L[m & (LO >= a) & (LO <= b) & (LA >= c) & (LA <= e)])) for k, (a, b, c, e) in sites.items()}
res["R2_extent"] = {"lon": [float(LO[m].min()), float(LO[m].max())], "lat": [float(LA[m].min()), float(LA[m].max())]}

# 3. PC2 tendency vs dQ
p2 = eof["cluster_2_pc2"]
dd = pd.DataFrame({"dq": q.diff(), "dp": p2.diff()}).loc[T0:T1]
res["dPC2_lead_vs_dQ"] = {k: float(dd.dq.corr(dd.dp.shift(k))) for k in range(-3, 11)}

# 4. band-pass chain (filter over 1993-2024, evaluate 2022-2024)
full = pd.concat([an[["ssh_coast_java", "ssh_coast_bali", "ssh_coast_sumba"]], q.rename("Q"),
                  (an.ssh_lombok_east - an.ssh_lombok_west).rename("tilt"), p2.rename("pc2")], axis=1).dropna()


def bp(x, lo, hi):
    b, a = butter(3, [1 / hi, 1 / lo], btype="band", fs=1)
    return filtfilt(b, a, x - x.mean())


res["bandpass_peak_lead"] = {}
for lo, hi in [(3, 20), (20, 90)]:
    f = pd.DataFrame({c: bp(full[c].values, lo, hi) for c in full}, index=full.index).loc[T0:T1]
    out = {}
    for a, b in [("ssh_coast_java", "ssh_coast_bali"), ("ssh_coast_bali", "ssh_coast_sumba"), ("ssh_coast_bali", "Q"),
                 ("pc2", "Q"), ("pc2", "tilt"), ("tilt", "Q")]:
        s = pd.Series({k: f[b].corr(f[a].shift(k)) for k in range(-6, 9)})
        k = int(s.abs().idxmax())
        out[f"{a}->{b}"] = {"lead_days": k, "r": float(s[k])}
    res["bandpass_peak_lead"][f"{lo}-{hi} d"] = out

# 5. persistence regression
z = pd.DataFrame({"q": q, "q1": q.shift(1), **{f"p{k}": p2.shift(k) for k in (1, 3, 5, 7)}}).dropna()
tr, te = z.loc[:"2019-12-31"], z.loc[T0:T1]
res["persistence_regression_test"] = {}
for cols in [["q1"], ["q1", "p1"], ["q1", "p1", "p3"], ["q1", "p1", "p5"], ["q1", "p1", "p3", "p5", "p7"]]:
    X = np.c_[np.ones(len(tr)), tr[cols]]
    b = np.linalg.lstsq(X, tr.q, rcond=None)[0]
    pr = np.c_[np.ones(len(te)), te[cols]] @ b
    res["persistence_regression_test"]["+".join(cols)] = {"MAE_Sv": float(np.mean(np.abs(te.q - pr))),
                                                          "R2": float(1 - ((te.q - pr) ** 2).sum() / ((te.q - te.q.mean()) ** 2).sum())}

# 6. shift test for coast and tilt
for c in ["ssh_coast_bali", "tilt"]:
    s = full[c].loc[T0:T1]
    r0, p = shift_p(s, full.Q.loc[T0:T1])
    res.setdefault("other_vs_Q", {})[c] = {"r0": r0, "p_shift": p}

(OUT / "r2_pc2_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "retained_R2_edges"}, indent=1, default=str))
print("retained R2 edges:", [(e["source"], e["lag_label"], round(e["rank_mean"], 1)) for e in res["retained_R2_edges"]])
