"""Flat dataset loader for ITF passage transport, regional EOF predictors, and calendar context."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

TRANSPORT_COLUMNS = [
    "java",
    "makassar",
    "maluku",
    "halmahera",
    "torres",
    "timor",
    "ombai",
    "lombok",
]


def build_time_features(time_values: pd.Series) -> np.ndarray:
    """Encode calendar dates into 7 normalized features (year + sin/cos month, day-of-month, day-of-year)."""
    timestamps = pd.to_datetime(time_values, errors="raise")
    year_norm = (timestamps.dt.year.to_numpy(dtype=np.float32) - 1993.0) / (2025.0 - 1993.0)
    month_angle = 2.0 * np.pi * (timestamps.dt.month.to_numpy(dtype=np.float32) - 1.0) / 12.0
    day_angle = 2.0 * np.pi * (timestamps.dt.day.to_numpy(dtype=np.float32) - 1.0) / 31.0
    yearday_angle = 2.0 * np.pi * (timestamps.dt.dayofyear.to_numpy(dtype=np.float32) - 1.0) / 366.0
    return np.column_stack(
        [
            year_norm,
            np.sin(month_angle),
            np.cos(month_angle),
            np.sin(day_angle),
            np.cos(day_angle),
            np.sin(yearday_angle),
            np.cos(yearday_angle),
        ]
    ).astype(np.float32)


@lru_cache(maxsize=1)
def _catalog_aliases() -> dict[str, Path]:
    root = Path(__file__).resolve().parents[1]
    catalog = root / "dataset/EOF/dataset_catalog.json"
    if not catalog.exists():
        return {}
    entries = json.loads(catalog.read_text(encoding="utf-8"))
    mapping = {
        **entries.get("renamed_paths", {}),
        **entries.get("intermediate_path_aliases", {}),
        **entries.get("relocation_path_aliases", {}),
    }
    prefixes = ("", root.as_posix() + "/")
    return {(p + old).casefold(): root / new for old, new in mapping.items() for p in prefixes}


def resolve_data_path(path_str: str | Path | None) -> Path:
    if path_str is None:
        raise FileNotFoundError("Data path must not be None.")
    root = Path(__file__).resolve().parents[1]
    raw = Path(path_str)
    for cand in ([raw] if raw.is_absolute() else [raw, root / raw]):
        if cand.exists():
            return cand
        key = str(cand).replace("\\", "/").removeprefix("./").casefold()
        aliased = _catalog_aliases().get(key)
        if aliased is not None and aliased.exists():
            return aliased
    raise FileNotFoundError(f"Data file not found: {path_str}")


def load_eof_feature_names(npy_path: Path, expected_dim: int, fallback_prefix: str) -> list[str]:
    stem = npy_path.stem
    for suffix in ("_train_1993-2019", "_validation_2020-2021", "_test_2022-2025"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for csv_cand in (npy_path.with_suffix(".csv"), npy_path.with_name(f"{stem}.csv")):
        if csv_cand.exists():
            cols = [c for c in pd.read_csv(csv_cand, nrows=0).columns if c.lower() not in {"time", "date", "unnamed: 0"}]
            if len(cols) == expected_dim:
                return [str(c) for c in cols]
    return [f"{fallback_prefix}_{idx:03d}" for idx in range(expected_dim)]


def load_aligned_eof(
    npy_path: str | Path,
    dates_npy: str | Path | None,
    target_dates: pd.Series,
    fallback_prefix: str,
) -> tuple[np.ndarray, list[str]]:
    arr_path = resolve_data_path(npy_path)
    dt_path = resolve_data_path(dates_npy) if dates_npy is not None else arr_path.with_name(f"{arr_path.stem}_dates.npy")
    values = np.asarray(np.load(arr_path, allow_pickle=False), dtype=np.float32)
    eof_dates = pd.to_datetime(np.load(dt_path, allow_pickle=False)).normalize()
    date_to_row = {ts: idx for idx, ts in enumerate(eof_dates)}
    req_dates = pd.to_datetime(target_dates).dt.normalize()
    missing = [str(ts.date()) for ts in req_dates if ts not in date_to_row]
    if missing:
        raise ValueError(f"EOF file {arr_path.name} missing dates: {missing[:5]}")
    rows = [date_to_row[ts] for ts in req_dates]
    aligned = values[rows].astype(np.float32, copy=False)
    names = load_eof_feature_names(arr_path, aligned.shape[1], fallback_prefix)
    return aligned, names


def compute_daily_climatology_frame(
    train_df: pd.DataFrame,
    columns: Sequence[str],
    smooth_window: int = 15,
    time_col: str = "time",
) -> pd.DataFrame:
    df = train_df.copy()
    df["doy"] = pd.to_datetime(df[time_col]).dt.dayofyear
    clim = df.groupby("doy")[list(columns)].mean().reindex(range(1, 367))
    clim = clim.interpolate(limit_direction="both")
    clim = clim.rolling(smooth_window, center=True, min_periods=1).mean()
    return clim.astype(np.float32)


def extract_frame_with_climatology(
    dataframe: pd.DataFrame,
    columns: Sequence[str],
    climatology: pd.DataFrame,
    time_col: str = "time",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    doys = pd.to_datetime(dataframe[time_col]).dt.dayofyear.to_numpy()
    seasonal = climatology.iloc[doys - 1][list(columns)].to_numpy(dtype=np.float32)
    raw = dataframe[list(columns)].to_numpy(dtype=np.float32)
    anomaly = raw - seasonal
    return raw, anomaly.astype(np.float32), seasonal


def _mean_std(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = arr.mean(axis=0).astype(np.float32)
    std = arr.std(axis=0, ddof=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def _standardize(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    safe_std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return ((arr - mean) / safe_std).astype(np.float32)


class ITFBaseDataset(Dataset):
    """Aligned standardized environmental EOF + deseasonalized transport history dataset."""

    def __init__(
        self,
        data_path: str | Path,
        ssh_npy: str | Path,
        wind_eof_npy: str | Path,
        sss_eof_npy: str | Path,
        sst_npy: str | Path,
        input_window: int = 60,
        output_window: int = 1,
        ssh_dates_npy: str | Path | None = None,
        wind_eof_dates_npy: str | Path | None = None,
        sss_eof_dates_npy: str | Path | None = None,
        sst_dates_npy: str | Path | None = None,
        time_col: str = "time",
        transport_cols: Sequence[str] = TRANSPORT_COLUMNS,
        climatology_smooth_window: int = 15,
        reference_dataset: "ITFBaseDataset | None" = None,
    ) -> None:
        self.input_window = int(input_window)
        self.output_window = int(output_window)
        self.transport_cols = list(transport_cols)
        self.history_transport_cols = list(transport_cols)

        df = pd.read_csv(resolve_data_path(data_path))
        self.date_values = pd.to_datetime(df[time_col]).reset_index(drop=True)

        ssh_raw, ssh_names = load_aligned_eof(ssh_npy, ssh_dates_npy, df[time_col], "ssh")
        wind_raw, wind_names = load_aligned_eof(wind_eof_npy, wind_eof_dates_npy, df[time_col], "wind")
        sss_raw, sss_names = load_aligned_eof(sss_eof_npy, sss_eof_dates_npy, df[time_col], "sss")
        sst_raw, sst_names = load_aligned_eof(sst_npy, sst_dates_npy, df[time_col], "sst")

        self.ssh_feature_names = [n if n.startswith("ssh_") else f"ssh_{n}" for n in ssh_names]
        self.wind_eof_feature_names = list(wind_names)
        self.sss_eof_feature_names = list(sss_names)
        self.sst_feature_names = [n if n.startswith("sst_") else f"sst_{n}" for n in sst_names]

        self.climatology = (
            compute_daily_climatology_frame(df, self.transport_cols, climatology_smooth_window, time_col)
            if reference_dataset is None
            else reference_dataset.climatology
        )
        self.raw_target_frame, self.anomaly_target_frame, self.seasonal_target_frame = extract_frame_with_climatology(
            df, self.transport_cols, self.climatology, time_col
        )

        if reference_dataset is None:
            self.ssh_mean, self.ssh_std = _mean_std(ssh_raw)
            self.wind_mean, self.wind_std = _mean_std(wind_raw)
            self.sss_mean, self.sss_std = _mean_std(sss_raw)
            self.sst_mean, self.sst_std = _mean_std(sst_raw)
            self.anomaly_feature_mean, self.anomaly_feature_std = _mean_std(self.anomaly_target_frame)
        else:
            self.ssh_mean, self.ssh_std = reference_dataset.ssh_mean, reference_dataset.ssh_std
            self.wind_mean, self.wind_std = reference_dataset.wind_mean, reference_dataset.wind_std
            self.sss_mean, self.sss_std = reference_dataset.sss_mean, reference_dataset.sss_std
            self.sst_mean, self.sst_std = reference_dataset.sst_mean, reference_dataset.sst_std
            self.anomaly_feature_mean = reference_dataset.anomaly_feature_mean
            self.anomaly_feature_std = reference_dataset.anomaly_feature_std

        # Canonical token/feature column order required by all saved checkpoints:
        # [SSH (31), Wind (60), SSS (45), SST (45), ITF transport history (8)] = 189 columns
        ssh_norm = _standardize(ssh_raw, self.ssh_mean, self.ssh_std)
        wind_norm = _standardize(wind_raw, self.wind_mean, self.wind_std)
        sss_norm = _standardize(sss_raw, self.sss_mean, self.sss_std)
        sst_norm = _standardize(sst_raw, self.sst_mean, self.sst_std)
        hist_norm = _standardize(self.anomaly_target_frame, self.anomaly_feature_mean, self.anomaly_feature_std)

        self.feature_frame = np.concatenate([ssh_norm, wind_norm, sss_norm, sst_norm, hist_norm], axis=1).astype(np.float32)
        self.ssh_feature_dim = ssh_norm.shape[1]
        self.wind_eof_feature_dim = wind_norm.shape[1]
        self.sss_eof_feature_dim = sss_norm.shape[1]
        self.sst_feature_dim = sst_norm.shape[1]
        self.itf_history_dim = hist_norm.shape[1]
        self.input_feature_dim = self.feature_frame.shape[1]
        self.time_features = build_time_features(df[time_col])

    def __len__(self) -> int:
        return max(len(self.raw_target_frame) - (self.input_window + self.output_window) + 1, 0)

    def __getitem__(self, idx: int):
        mid = idx + self.input_window
        end = mid + self.output_window
        return (
            torch.tensor(self.feature_frame[idx:mid], dtype=torch.float32),
            torch.tensor(self.time_features[idx:mid], dtype=torch.float32),
            torch.tensor(self.raw_target_frame[mid:end], dtype=torch.float32),
        )


class ITFTargetDataset(Dataset):
    """View of ITFBaseDataset selecting one or more target passages for training and evaluation."""

    def __init__(self, base_dataset: ITFBaseDataset, target_names: Sequence[str] | None = None) -> None:
        self.base = base_dataset
        self.target_names = list(target_names or TRANSPORT_COLUMNS)
        self.target_indices = [base_dataset.transport_cols.index(col) for col in self.target_names]
        env_dim = (
            base_dataset.ssh_feature_dim
            + base_dataset.wind_eof_feature_dim
            + base_dataset.sss_eof_feature_dim
            + base_dataset.sst_feature_dim
        )
        self.target_feature_indices = [env_dim + idx for idx in self.target_indices]
        self.target_mean = base_dataset.anomaly_feature_mean[self.target_indices].astype(np.float32)
        self.target_std = np.where(
            base_dataset.anomaly_feature_std[self.target_indices] < 1e-6,
            1.0,
            base_dataset.anomaly_feature_std[self.target_indices],
        ).astype(np.float32)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        mid = idx + self.base.input_window
        end = mid + self.base.output_window
        input_seq = self.base.feature_frame[idx:mid]
        input_time = self.base.time_features[idx:mid]
        target_anom = self.base.anomaly_target_frame[mid:end, self.target_indices]
        target_raw = self.base.raw_target_frame[mid:end, self.target_indices]
        target_seasonal = self.base.seasonal_target_frame[mid:end, self.target_indices]
        target_norm = (target_anom - self.target_mean[None, :]) / self.target_std[None, :]
        last_raw = self.base.raw_target_frame[mid - 1 : mid, self.target_indices].astype(np.float32)
        return (
            torch.tensor(input_seq, dtype=torch.float32),
            torch.tensor(input_time, dtype=torch.float32),
            torch.tensor(target_norm.T, dtype=torch.float32),
            torch.tensor(target_seasonal.T, dtype=torch.float32),
            torch.tensor(target_raw.T, dtype=torch.float32),
            torch.tensor(last_raw.T, dtype=torch.float32),
        )


def build_feature_labels(dataset: ITFBaseDataset) -> list[str]:
    itf_labels = [f"itf_{col}" for col in dataset.history_transport_cols]
    return (
        list(dataset.ssh_feature_names)
        + list(dataset.wind_eof_feature_names)
        + list(dataset.sss_eof_feature_names)
        + list(dataset.sst_feature_names)
        + itf_labels
    )


def physical_group_for_feature(label: str) -> str:
    if label.startswith("ssh_"):
        return "ssh_eof"
    if label.startswith(("taux_", "tauy_", "curl_", "tau_", "ssw_", "wind_")):
        return "wind_stress"
    if label.startswith("sss_"):
        return "sss_eof"
    if label.startswith("sst_"):
        return "sst_eof"
    if label.startswith("itf_"):
        return "itf_transport_history"
    return "unknown"


def build_feature_physical_groups(labels: Sequence[str]) -> list[str]:
    return [physical_group_for_feature(lbl) for lbl in labels]
