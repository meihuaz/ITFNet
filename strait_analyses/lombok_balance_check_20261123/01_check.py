"""Lombok: is the along-strait sea-level head in quasi-steady balance with transport, and is friction the balancing term?

Tests (GLORYS daily anomalies; Q south positive; head = north box minus south box SSH):
A. Lead-lag of head vs Q and vs dQ (2022-2024 and 1993-2024).
B. Cross-spectral coherence and phase of head vs Q by period band (1993-2024).
   Quasi-steady balance (head ~ drag * u): phase ~ 0. Acceleration-dominated (head ~ du/dt): head leads by ~90 deg.
C. Magnitudes: pressure-head acceleration g*dh/L versus observed du/dt; drag rate needed to balance the head
   versus quadratic bottom drag Cd*|u|/H.
Inputs: lombok_timor_dynamics/data/physical_anomalies.csv, physical_indices_raw.csv (not used), axis_pressure_20261111/data/lombok_raw.csv (mean Q),
        axis_pressure_20261111/data/lombok_pilot.npz (section geometry), lombok_timor_dynamics/config.py boxes.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent
G = 9.81
CD = 2.5e-3

an = pd.read_csv(ROOT / "lombok_timor_dynamics/data/physical_anomalies.csv", parse_dates=["date"]).set_index("date")
raw = pd.read_csv(ROOT / "axis_pressure_20261111/data/lombok_raw.csv", parse_dates=["date"], usecols=["date", "Qoriginal_full"]).set_index("date")
z = np.load(ROOT / "axis_pressure_20261111/data/lombok_pilot.npz")
dz = np.diff(z["interfaces"])
H_col = (z["vw_ref"] * dz[:, None]).sum(0)
A = float((H_col * z["width"]).sum())                    # m2, wet section area
W = float(z["width"][H_col > 0].sum())                   # m, wet width
H = A / W                                                # m, mean depth
# box centres: north 115.4-116.4E 8-7S, south 115.4-116.4E 9.75-8.75S
L = (9.25 - 7.5) * 111.2e3                               # m

res = {"section_area_m2": A, "wet_width_m": W, "mean_depth_m": H, "box_distance_m": L}


def lagcorr(x, y, lags):
    return {k: float(y.corr(x.shift(k))) for k in lags}    # k > 0: x leads y


for name, (t0, t1) in {"2022_2024": ("2022-01-01", "2024-12-15"), "1993_2024": ("1993-01-01", "2024-12-15")}.items():
    d = an.loc[t0:t1]
    q, h = d["lombok"], d["ssh_lombok_north"] - d["ssh_lombok_south"]
    dq = q.diff()
    hm = (h + h.shift(1)) / 2
    res[f"lag_head_Q_{name}"] = lagcorr(h, q, range(-10, 11))
    res[f"lag_head_dQ_{name}"] = lagcorr(hm, dq, range(-10, 11))
    res[f"acf1_{name}"] = {"Q": float(q.autocorr(1)), "head": float(h.autocorr(1))}

# B. cross spectrum over 1993-2024
d = an.loc["1993-01-01":"2024-12-15"]
q = (d["lombok"] - d["lombok"].mean()).values
h = ((d["ssh_lombok_north"] - d["ssh_lombok_south"]) - (d["ssh_lombok_north"] - d["ssh_lombok_south"]).mean()).values
nper = 512
f, Phq = signal.csd(h, q, fs=1.0, nperseg=nper, detrend="linear")
_, Phh = signal.welch(h, fs=1.0, nperseg=nper, detrend="linear")
_, Pqq = signal.welch(q, fs=1.0, nperseg=nper, detrend="linear")
bands = {"3-7 d": (3, 7), "7-20 d": (7, 20), "20-60 d": (20, 60), "60-180 d": (60, 180)}
spec = {}
for b, (p0, p1) in bands.items():
    m = (f > 1 / p1) & (f <= 1 / p0)
    S = Phq[m].sum()
    coh = float(np.abs(S) ** 2 / (Phh[m].sum() * Pqq[m].sum()))
    # scipy csd(x,y) = conj(X)*Y; negative angle: y (Q) lags x (head) (checked with a synthetic 2-day lag)
    spec[b] = {"coherence": coh, "phase_deg_Q_lags_head": float(np.degrees(np.angle(S))), "nfreq": int(m.sum())}
res["cross_spectrum_head_Q"] = spec

# C. magnitudes (2022-2024)
d = an.loc["2022-01-01":"2024-12-15"]
qa = d["lombok"] * 1e6                                   # m3/s
ha = d["ssh_lombok_north"] - d["ssh_lombok_south"]
ua = qa / A
dudt = ua.diff() / 86400.0
acc_head = G * ha / L
slope_u_on_h = float(np.polyfit(ha.values, ua.values, 1)[0])     # (m/s) per m of head
r_needed = G / (L * slope_u_on_h)                                 # s-1, linear drag that makes head = r*u
q_mean = float(raw.loc["2022-01-01":"2024-12-15", "Qoriginal_full"].mean()) * 1e6
u_mean = abs(q_mean) / A
r_bottom = CD * u_mean / H                                        # linearised quadratic drag about the mean flow
res["magnitudes"] = {
    "sd_head_m": float(ha.std()),
    "sd_pressure_accel_m_s2": float(acc_head.std()),
    "sd_observed_dudt_m_s2": float(dudt.std()),
    "ratio_pressure_to_observed": float(acc_head.std() / dudt.std()),
    "sd_u_anom_m_s": float(ua.std()),
    "mean_Q_Sv": q_mean / 1e6,
    "mean_u_m_s": u_mean,
    "regression_u_on_head_(m/s)/m": slope_u_on_h,
    "drag_rate_needed_s-1": r_needed,
    "drag_timescale_needed_days": 1 / r_needed / 86400,
    "bottom_drag_rate_Cd_u_over_H_s-1": r_bottom,
    "bottom_drag_timescale_days": 1 / r_bottom / 86400,
    "ratio_needed_to_bottom_drag": r_needed / r_bottom,
}
(OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

print(json.dumps({k: v for k, v in res.items() if not k.startswith("lag_")}, indent=1))
for k in ["lag_head_Q_2022_2024", "lag_head_dQ_2022_2024", "lag_head_Q_1993_2024"]:
    s = pd.Series(res[k]); print(k, "peak lag", int(s.abs().idxmax()), round(s[s.abs().idxmax()], 3),
                                   "r0", round(s[0], 3), "| -2..2:", s.loc[-2:2].round(3).to_dict())
