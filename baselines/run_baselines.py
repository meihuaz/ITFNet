"""Unified flat runner for Persistence, History-only Transformer, and full-input neural baselines.

All neural baselines are trained independently per passage using the same input scope as ITFNet:
  - Full-input baselines (LSTM, Transformer, iTransformer, PatchTST):
    181 environmental EOF features + target passage's own 60-day transport history (182 features) + 7 calendar features.
  - History-only Transformer:
    target passage's own 60-day transport history (1 feature) + 7 calendar features.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.models import (
    AllFeatureITransformer,
    AllFeatureLSTM,
    AllFeaturePatchTST,
    AllFeatureTransformer,
    TargetOwnHistoryTransformer,
)
from dataloader.itf_dataset import ITFBaseDataset, ITFTargetDataset, TRANSPORT_COLUMNS
from model.itf_net import denormalize_targets
import train as main_train


def evaluate_persistence(test_ds: ITFTargetDataset) -> dict[str, float]:
    raw = test_ds.base.raw_target_frame
    win = test_ds.base.input_window
    obs = raw[win : win + len(test_ds)]
    pers = raw[win - 1 : win - 1 + len(test_ds)]
    maes = np.abs(obs - pers).mean(axis=0)
    out = {col: float(m) for col, m in zip(test_ds.target_names, maes)}
    out["macro"] = float(maes.mean())
    return out


def build_baseline_model(
    model_name: str,
    input_dim: int,
    time_dim: int,
    target_indices: list[int],
    context_length: int,
) -> nn.Module:
    n_tgt = len(target_indices)
    if model_name == "lstm":
        return AllFeatureLSTM(input_dim, time_dim, n_tgt)
    if model_name == "transformer":
        return AllFeatureTransformer(input_dim, time_dim, n_tgt, context_length=context_length)
    if model_name == "itransformer":
        return AllFeatureITransformer(input_dim, time_dim, n_tgt, context_length=context_length, target_feature_indices=target_indices)
    if model_name == "patchtst":
        return AllFeaturePatchTST(input_dim, time_dim, n_tgt, context_length=context_length, target_feature_indices=target_indices)
    if model_name == "history_only":
        return TargetOwnHistoryTransformer(num_targets=n_tgt, context_length=context_length, time_feature_dim=time_dim)
    raise ValueError(f"Unknown baseline model: {model_name}")


def build_passage_tensor_dataset(base_ds: ITFBaseDataset, target_name: str) -> tuple[TensorDataset, float, float, int]:
    """Construct pre-sliced sliding-window TensorDataset containing [181 env EOFs + 1 own transport history]."""
    t_idx = base_ds.transport_cols.index(target_name)
    env_dim = (
        base_ds.ssh_feature_dim
        + base_ds.wind_eof_feature_dim
        + base_ds.sss_eof_feature_dim
        + base_ds.sst_feature_dim
    )
    keep_cols = list(range(env_dim)) + [env_dim + t_idx]
    feat_sub = torch.from_numpy(base_ds.feature_frame[:, keep_cols]).float()  # [T, 182]
    time_all = torch.from_numpy(base_ds.time_features).float()                # [T, 7]

    win = base_ds.input_window
    hor = base_ds.output_window
    n_samples = len(base_ds)

    # Unfold [T, C] -> [N, C, win] -> [N, win, C]
    x_seq = feat_sub[: n_samples + win - 1].unfold(0, win, 1).permute(0, 2, 1).contiguous()
    t_seq = time_all[: n_samples + win - 1].unfold(0, win, 1).permute(0, 2, 1).contiguous()

    t_mean = float(base_ds.anomaly_feature_mean[t_idx])
    raw_std = float(base_ds.anomaly_feature_std[t_idx])
    t_std = 1.0 if raw_std < 1e-6 else raw_std

    anom = base_ds.anomaly_target_frame[win : win + n_samples, t_idx : t_idx + hor]
    seasonal = base_ds.seasonal_target_frame[win : win + n_samples, t_idx : t_idx + hor]
    raw = base_ds.raw_target_frame[win : win + n_samples, t_idx : t_idx + hor]
    norm = (anom - t_mean) / t_std

    y_norm = torch.from_numpy(norm).float().unsqueeze(1)        # [N, 1, 1]
    y_seas = torch.from_numpy(seasonal).float().unsqueeze(1)    # [N, 1, 1]
    y_raw = torch.from_numpy(raw).float().unsqueeze(1)          # [N, 1, 1]
    return TensorDataset(x_seq, t_seq, y_norm, y_seas, y_raw), t_mean, t_std, env_dim


def forward_residual_plus_base(
    model: nn.Module,
    model_name: str,
    inputs: torch.Tensor,
    time_feat: torch.Tensor,
    target_feat_idx: torch.Tensor,
) -> torch.Tensor:
    tgt_hist = inputs.index_select(2, target_feat_idx)
    base = tgt_hist[:, -1:, :].transpose(1, 2)
    residual = model(tgt_hist, time_feat) if model_name == "history_only" else model(inputs, time_feat)
    return base + residual


@torch.no_grad()
def eval_single_passage(
    model: nn.Module,
    model_name: str,
    loader: DataLoader,
    criterion: nn.Module,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    target_feat_idx: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    device = target_mean.device
    abs_sum = 0.0
    count = 0
    total_loss = 0.0
    for batch in loader:
        inputs, time_feat, targets, seasonal, raw = [x.to(device) for x in batch]
        preds = forward_residual_plus_base(model, model_name, inputs, time_feat, target_feat_idx)
        total_loss += float(criterion(preds, targets).item())
        pred_raw = denormalize_targets(preds, target_mean, target_std) + seasonal
        abs_sum += float((pred_raw - raw).abs().sum().double().item())
        count += int(pred_raw.numel())
    return {
        "raw_mae": abs_sum / max(count, 1),
        "loss": total_loss / max(len(loader), 1),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    b_cfg = main_train.load_passage_configs().get("baselines", {})
    seeds_default = main_train.load_passage_configs().get("common", {}).get("seeds", [2, 4, 7, 11, 42])
    p = argparse.ArgumentParser(description="Train or evaluate per-passage ITF transport baseline models.")
    p.add_argument(
        "--model",
        choices=["persistence", "history_only", "lstm", "transformer", "itransformer", "patchtst"],
        default="transformer",
    )
    p.add_argument("--targets", nargs="+", choices=TRANSPORT_COLUMNS, default=list(TRANSPORT_COLUMNS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(seeds_default))
    p.add_argument("--epochs", type=int, default=None, help="Defaults to passage_configs.yaml (30 for history_only, 25 for full-input).")
    p.add_argument("--batch-size", type=int, default=int(b_cfg.get("batch_size", 64)))
    p.add_argument("--lr", type=float, default=float(b_cfg.get("lr", 3e-4)))
    p.add_argument("--weight-decay", type=float, default=float(b_cfg.get("weight_decay", 1e-3)))
    p.add_argument("--grad-clip", type=float, default=float(b_cfg.get("grad_clip", 0.5)))
    p.add_argument("--huber-beta", type=float, default=float(b_cfg.get("huber_beta", 0.5)))
    p.add_argument("--save-root", type=Path, default=None)
    return p.parse_args(argv)


def train_passage_seed(
    model_name: str,
    target_name: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    huber_beta: float,
    train_tds: TensorDataset,
    val_tds: TensorDataset,
    test_tds: TensorDataset,
    t_mean_val: float,
    t_std_val: float,
    local_target_idx: int,
    time_dim: int,
    context_length: int,
    run_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    main_train.set_seed(seed)
    train_loader = DataLoader(train_tds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_tds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_tds, batch_size=256, shuffle=False)

    input_dim = local_target_idx + 1  # 181 env + 1 own history = 182
    model = build_baseline_model(model_name, input_dim, time_dim, [local_target_idx], context_length).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.HuberLoss(delta=huber_beta)

    target_mean = torch.tensor([t_mean_val], dtype=torch.float32, device=device)
    target_std = torch.tensor([t_std_val], dtype=torch.float32, device=device)
    target_feat_idx = torch.tensor([local_target_idx], dtype=torch.long, device=device)

    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = run_dir / "best_model.pt"
    best_val = math.inf
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            inputs, time_feat, targets = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = forward_residual_plus_base(model, model_name, inputs, time_feat, target_feat_idx)
            loss = criterion(preds, targets)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        val_m = eval_single_passage(model, model_name, val_loader, criterion, target_mean, target_std, target_feat_idx)
        if val_m["raw_mae"] < best_val:
            best_val = val_m["raw_mae"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_m,
                    "target": target_name,
                    "seed": seed,
                },
                best_ckpt,
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    val_final = eval_single_passage(model, model_name, val_loader, criterion, target_mean, target_std, target_feat_idx)
    test_final = eval_single_passage(model, model_name, test_loader, criterion, target_mean, target_std, target_feat_idx)

    run_config = {
        "model_type": model_name,
        "training_scope": "single_passage_independent",
        "input_scope": "own_history_only" if model_name == "history_only" else "181_env_eof_plus_own_history",
        "target": target_name,
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "huber_beta": huber_beta,
        "input_feature_dim": 1 if model_name == "history_only" else input_dim,
        "time_feature_dim": time_dim,
        "context_length": context_length,
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    summary = {
        "model": model_name,
        "target": target_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_raw_mae": best_val,
        "final_val": {f"raw_mae_{target_name}": val_final["raw_mae"], "loss": val_final["loss"]},
        "final_test": {f"raw_mae_{target_name}": test_final["raw_mae"], "loss": test_final["loss"]},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "model": model_name,
        "seed": seed,
        "target": target_name,
        "val_mae_Sv": val_final["raw_mae"],
        "test_mae_Sv": test_final["raw_mae"],
        "best_epoch": best_epoch,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    base_args = main_train.parse_args(argv=[])
    train_base = main_train.build_base_dataset(base_args, "train")
    val_base = main_train.build_base_dataset(base_args, "val", train_base)
    test_base = main_train.build_base_dataset(base_args, "test", train_base)

    if args.model == "persistence":
        all_test_ds = ITFTargetDataset(test_base, TRANSPORT_COLUMNS)
        print(json.dumps(evaluate_persistence(all_test_ds), indent=2))
        return

    b_cfg = main_train.load_passage_configs().get("baselines", {})
    epochs = args.epochs or int(b_cfg.get("history_only_epochs", 30) if args.model == "history_only" else b_cfg.get("full_input_epochs", 25))
    save_root = args.save_root or (
        REPO_ROOT / "outputs/history_only_multiseed_20261127"
        if args.model == "history_only"
        else REPO_ROOT / "outputs/baseline_multiseed_20261127" / args.model
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    time_dim = train_base.time_features.shape[1]

    seed_rows: list[dict[str, object]] = []
    for target_name in args.targets:
        train_tds, t_mean, t_std, env_dim = build_passage_tensor_dataset(train_base, target_name)
        val_tds, _, _, _ = build_passage_tensor_dataset(val_base, target_name)
        test_tds, _, _, _ = build_passage_tensor_dataset(test_base, target_name)
        for seed in args.seeds:
            run_dir = save_root / target_name / f"seed{seed}"
            res = train_passage_seed(
                model_name=args.model,
                target_name=target_name,
                seed=seed,
                epochs=epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                huber_beta=args.huber_beta,
                train_tds=train_tds,
                val_tds=val_tds,
                test_tds=test_tds,
                t_mean_val=t_mean,
                t_std_val=t_std,
                local_target_idx=env_dim,
                time_dim=time_dim,
                context_length=base_args.input_window,
                run_dir=run_dir,
                device=device,
            )
            seed_rows.append(res)
            print(
                f"{args.model:12s} | {target_name:10s} | seed={seed:<2d} | "
                f"val={res['val_mae_Sv']:.4f} Sv | test={res['test_mae_Sv']:.4f} Sv",
                flush=True,
            )

    save_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(seed_rows).to_csv(save_root / f"{args.model}_per_passage_seed_metrics.csv", index=False)


if __name__ == "__main__":
    main()
