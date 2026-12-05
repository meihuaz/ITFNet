"""Single-entry training script for passage-specific ITF transport forecasting (ITFNet)."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataloader.itf_dataset import (
    ITFBaseDataset,
    ITFTargetDataset,
    TRANSPORT_COLUMNS,
    build_feature_labels,
    build_feature_physical_groups,
)
from model.itf_net import ITFNet, denormalize_targets, evaluate_model, parse_lag_windows
from model.mask_utils import apply_causal_prior_mask

CONFIG_YAML_PATH = REPO_ROOT / "passage_configs.yaml"
DATA_ROOT = REPO_ROOT / "dataset"
EOF_ROOT = DATA_ROOT / "EOF"
SSH_STEM = "SSH_GLORYS_EOF_features_100E-140E_15S-10N"
WIND_STEM = "SSW_ERA5_EOF_features_100E-140E_15S-10N"
SSS_STEM = "SSS_EOF_features_100E-140E_15S-10N"
SST_STEM = "SST_EOF_features_100E-140E_15S-10N"

TARGETS = tuple(TRANSPORT_COLUMNS)
SOURCE_MODE_GROUPS: dict[str, tuple[str, ...]] = {
    "all": ("ssh", "wind", "sss", "sst"),
    "ssh-sst-wind-sss": ("ssh", "wind", "sst", "sss"),
    "no-ssh": ("wind", "sst", "sss"),
    "no-wind": ("ssh", "sst", "sss"),
    "no-sss": ("ssh", "wind", "sst"),
    "no-sst": ("ssh", "wind", "sss"),
    "ssh": ("ssh",),
    "wind": ("wind",),
    "sss": ("sss",),
    "sst": ("sst",),
}


def load_passage_configs(config_path: str | Path = CONFIG_YAML_PATH) -> dict[str, object]:
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_stage_defaults(
    target_name: str,
    masked: bool,
    config_path: str | Path = CONFIG_YAML_PATH,
) -> tuple[dict[str, object], dict[str, object]]:
    cfg = load_passage_configs(config_path)
    common = {k: v for k, v in cfg.get("common", {}).items() if k != "seeds"}
    base = dict(cfg["stage2_masked_defaults" if masked else "stage1_unmasked_defaults"])
    p_info = dict(cfg["passages"][target_name])
    overrides = dict(p_info.get("masked" if masked else "unmasked", {}) or {})
    merged = {**common, **base, **overrides}
    if "lag_windows" in merged:
        merged["lag_windows"] = parse_lag_windows(merged["lag_windows"])
    return merged, p_info


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args(default_target: str = "java", argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ITFNet for one-day-ahead passage transport forecasting.")
    p.add_argument("--config-yaml", default=str(CONFIG_YAML_PATH), help="Path to passage hyperparameter YAML.")
    p.add_argument("--target-name", default=default_target, choices=TARGETS)
    p.add_argument("--use-selected-mask", action="store_true", help="Automatically load the passage's selected K <= 100 mask from passage_configs.yaml.")
    p.add_argument("--train-csv", default=str(DATA_ROOT / "transport/train_timeseries_all_depth.csv"))
    p.add_argument("--val-csv", default=str(DATA_ROOT / "transport/validation_timeseries_all_depth.csv"))
    p.add_argument("--test-csv", default=str(DATA_ROOT / "transport/test_timeseries_all_depth_common_dates_2022-2024-12-15.csv"))

    for split in ("train", "val", "test"):
        p.add_argument(f"--{split}-ssh-npy", default=str(EOF_ROOT / f"ssh_glorys/features/{SSH_STEM}.npy"))
        p.add_argument(f"--{split}-ssh-dates-npy", default=str(EOF_ROOT / f"ssh_glorys/features/{SSH_STEM}_dates.npy"))
        p.add_argument(f"--{split}-wind-npy", default=str(EOF_ROOT / f"windstress_era5/features/{WIND_STEM}.npy"))
        p.add_argument(f"--{split}-wind-dates-npy", default=str(EOF_ROOT / f"windstress_era5/features/{WIND_STEM}_dates.npy"))
        p.add_argument(f"--{split}-sss-npy", default=str(EOF_ROOT / f"sss_cmems_multiobs/features/{SSS_STEM}.npy"))
        p.add_argument(f"--{split}-sss-dates-npy", default=str(EOF_ROOT / f"sss_cmems_multiobs/features/{SSS_STEM}_dates.npy"))
        p.add_argument(f"--{split}-sst-npy", default=str(EOF_ROOT / f"sst_oisst/features/{SST_STEM}.npy"))
        p.add_argument(f"--{split}-sst-dates-npy", default=str(EOF_ROOT / f"sst_oisst/features/{SST_STEM}_dates.npy"))

    p.add_argument("--time-col", default="time")
    p.add_argument("--input-window", type=int, default=60)
    p.add_argument("--output-window", type=int, default=1)
    p.add_argument("--climatology-smooth-window", type=int, default=15)
    p.add_argument("--lag-windows", type=parse_lag_windows, default=parse_lag_windows("0:3,3:7,7:14,14:30,30:60"))
    p.add_argument("--source-mode", choices=sorted(SOURCE_MODE_GROUPS), default="ssh-sst-wind-sss")
    p.add_argument("--causal-prior-yaml", default=None)

    p.add_argument("--temporal-encoder-type", choices=["lstm", "transformer"], default="lstm")
    p.add_argument("--attention-gate-mode", choices=["fixed_binary", "log_prior", "contribution", "none"], default="fixed_binary")
    p.add_argument("--attention-edge-init", type=float, default=0.0)
    p.add_argument("--target-history-query", type=bool, default=True)
    p.add_argument("--use-lag-stat-features", type=bool, default=True)
    p.add_argument("--target-head-mode", choices=["shared", "target_specific"], default="target_specific")
    p.add_argument("--time-embedding-dim", type=int, default=16)
    p.add_argument("--time-hidden-dim", type=int, default=32)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dim-feedforward", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--input-dropout", type=float, default=0.0)

    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--input-noise-std", type=float, default=0.01)
    p.add_argument("--huber-beta", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-dir", default="outputs/fixed_binary/${target_name}_day1_lag_latest_eof_scratch_seed${seed}")

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config-yaml", default=str(CONFIG_YAML_PATH))
    pre.add_argument("--target-name", default=default_target)
    pre.add_argument("--causal-prior-yaml", default=None)
    pre.add_argument("--use-selected-mask", action="store_true")
    known, _ = pre.parse_known_args(argv)

    is_masked = bool(known.causal_prior_yaml or known.use_selected_mask)
    stage_defaults, p_info = resolve_stage_defaults(known.target_name, masked=is_masked, config_path=known.config_yaml)
    if known.use_selected_mask and not known.causal_prior_yaml:
        stage_defaults["causal_prior_yaml"] = str(REPO_ROOT / str(p_info["mask_yaml"]))
    p.set_defaults(**stage_defaults)
    return p.parse_args(argv)


def build_base_dataset(args: argparse.Namespace, split: str, reference: ITFBaseDataset | None = None) -> ITFBaseDataset:
    return ITFBaseDataset(
        data_path=getattr(args, f"{split}_csv"),
        ssh_npy=getattr(args, f"{split}_ssh_npy"),
        wind_eof_npy=getattr(args, f"{split}_wind_npy"),
        sss_eof_npy=getattr(args, f"{split}_sss_npy"),
        sst_npy=getattr(args, f"{split}_sst_npy"),
        ssh_dates_npy=getattr(args, f"{split}_ssh_dates_npy", None),
        wind_eof_dates_npy=getattr(args, f"{split}_wind_dates_npy", None),
        sss_eof_dates_npy=getattr(args, f"{split}_sss_dates_npy", None),
        sst_dates_npy=getattr(args, f"{split}_sst_dates_npy", None),
        input_window=args.input_window,
        output_window=args.output_window,
        time_col=getattr(args, "time_col", "time"),
        climatology_smooth_window=getattr(args, "climatology_smooth_window", 15),
        reference_dataset=reference,
    )


def select_sources(dataset: ITFBaseDataset, source_mode: str) -> tuple[list[int], list[str], list[str], list[dict[str, object]]]:
    all_labels = build_feature_labels(dataset)
    all_groups = build_feature_physical_groups(all_labels)
    by_group = {
        "ssh": [i for i, g in enumerate(all_groups) if g == "ssh_eof"],
        "wind": [i for i, g in enumerate(all_groups) if g == "wind_stress"],
        "sss": [i for i, g in enumerate(all_groups) if g == "sss_eof"],
        "sst": [i for i, g in enumerate(all_groups) if g == "sst_eof"],
    }
    indices = [idx for g in SOURCE_MODE_GROUPS[source_mode] for idx in by_group[g]]
    labels = [all_labels[i] for i in indices]
    groups = [all_groups[i] for i in indices]
    rows = [{"source_index": i, "source": all_labels[i], "physical_group": all_groups[i], "selection": source_mode} for i in indices]
    return indices, labels, groups, rows


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def export_test_predictions(model: ITFNet, dataset: ITFTargetDataset, loader: DataLoader, save_dir: Path, device: torch.device) -> None:
    model.eval()
    target_mean = torch.tensor(dataset.target_mean, dtype=torch.float32, device=device)
    target_std = torch.tensor(dataset.target_std, dtype=torch.float32, device=device)
    rows: list[dict[str, object]] = []
    sample_offset = 0
    for batch in loader:
        inputs, time_feat, _, target_seasonal, target_raw, last_raw = batch
        preds = model(inputs.to(device), time_feat.to(device))
        pred_raw = (denormalize_targets(preds, target_mean, target_std) + target_seasonal.to(device)).cpu().numpy()
        obs_raw = target_raw.numpy()
        pers_raw = last_raw.numpy()
        for b in range(pred_raw.shape[0]):
            date_idx = sample_offset + b + dataset.base.input_window
            forecast_date = str(dataset.base.date_values.iloc[date_idx].date())
            rows.append(
                {
                    "sample_index": sample_offset + b,
                    "forecast_date": forecast_date,
                    "target": dataset.target_names[0],
                    "observed_Sv": float(obs_raw[b, 0, 0]),
                    "predicted_Sv": float(pred_raw[b, 0, 0]),
                    "persistence_Sv": float(pers_raw[b, 0, 0]),
                }
            )
        sample_offset += pred_raw.shape[0]
    save_csv(save_dir / "test_predictions_long.csv", rows)


def main(default_target: str = "java", argv: list[str] | None = None) -> None:
    args = parse_args(default_target=default_target, argv=argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir_str = args.save_dir.replace("${target_name}", args.target_name).replace("${seed}", str(args.seed))
    save_dir = Path(save_dir_str)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_base = build_base_dataset(args, "train")
    val_base = build_base_dataset(args, "val", train_base)
    test_base = build_base_dataset(args, "test", train_base)

    target_labels = [args.target_name]
    train_ds = ITFTargetDataset(train_base, target_labels)
    val_ds = ITFTargetDataset(val_base, target_labels)
    test_ds = ITFTargetDataset(test_base, target_labels)

    source_indices, source_labels, source_groups, source_rows = select_sources(train_base, args.source_mode)
    save_csv(save_dir / "selected_sources.csv", source_rows)

    lag_windows = parse_lag_windows(args.lag_windows)
    source_lag_mask = [[1.0] * len(source_indices) for _ in lag_windows]
    prior_info = None
    if args.causal_prior_yaml:
        prior_path = Path(args.causal_prior_yaml)
        if not prior_path.is_absolute():
            prior_path = REPO_ROOT / prior_path
        source_lag_mask, prior_info = apply_causal_prior_mask(
            source_lag_mask,
            prior_path,
            source_labels,
            len(source_indices),
            lag_windows,
            expected_target=args.target_name,
        )

    model = ITFNet(
        input_feature_dim=train_base.input_feature_dim,
        time_feature_dim=train_base.time_features.shape[1],
        context_length=args.input_window,
        horizon=args.output_window,
        target_feature_indices=train_ds.target_feature_indices,
        source_indices=source_indices,
        source_lag_mask=source_lag_mask,
        target_names=target_labels,
        lag_windows=lag_windows,
        time_hidden_dim=args.time_hidden_dim,
        time_embedding_dim=args.time_embedding_dim,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        input_dropout=args.input_dropout,
        attention_edge_init=args.attention_edge_init,
        attention_gate_mode=args.attention_gate_mode,
        target_history_query=args.target_history_query,
        temporal_encoder_type=args.temporal_encoder_type,
        use_lag_stat_features=args.use_lag_stat_features,
        target_head_mode=args.target_head_mode,
    ).to(device)

    config = {
        **vars(args),
        "lag_windows": [list(w) for w in lag_windows],
        "target_labels": target_labels,
        "source_indices": source_indices,
        "source_labels": source_labels,
        "source_physical_groups": source_groups,
        "target_feature_indices": train_ds.target_feature_indices,
        "target_mean": train_ds.target_mean.tolist(),
        "target_std": train_ds.target_std.tolist(),
        "dynamic_source_lag_mask": source_lag_mask,
    }
    (save_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    criterion = nn.HuberLoss(delta=args.huber_beta)
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    target_mean = torch.tensor(train_ds.target_mean, dtype=torch.float32, device=device)
    target_std = torch.tensor(train_ds.target_std, dtype=torch.float32, device=device)

    best_val = math.inf
    best_ckpt_path = save_dir / f"best_{args.target_name}_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            inputs, time_feat, targets = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            if args.input_noise_std > 0:
                inputs = inputs + torch.randn_like(inputs) * args.input_noise_std
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs, time_feat), targets)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        val_metrics = evaluate_model(model, val_loader, criterion, target_mean, target_std, target_labels)
        val_mae = val_metrics[f"raw_mae_{args.target_name}"]
        if val_mae < best_val:
            best_val = val_mae
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "metrics": val_metrics,
                },
                best_ckpt_path,
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs} | val_MAE ({args.target_name}) = {val_mae:.4f} Sv (best = {best_val:.4f} Sv)")

    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    final_train = evaluate_model(model, train_loader, criterion, target_mean, target_std, target_labels)
    final_val = evaluate_model(model, val_loader, criterion, target_mean, target_std, target_labels)
    final_test = evaluate_model(model, test_loader, criterion, target_mean, target_std, target_labels)
    export_test_predictions(model, test_ds, test_loader, save_dir, device)

    summary = {
        "target_name": args.target_name,
        "best_val_target": best_val,
        "final_train_target": final_train[f"raw_mae_{args.target_name}"],
        "final_val_target": final_val[f"raw_mae_{args.target_name}"],
        "final_test_target": final_test[f"raw_mae_{args.target_name}"],
        "final_train": final_train,
        "final_val": final_val,
        "final_test": final_test,
        "causal_prior": prior_info,
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Finished {args.target_name}: test_MAE = {summary['final_test_target']:.4f} Sv")


if __name__ == "__main__":
    main()
