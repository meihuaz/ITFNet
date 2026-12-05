"""Flat inference-time perturbation evaluator for variable-family, lag-window, and regional contributions."""
from __future__ import annotations

from argparse import Namespace
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy import stats
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataloader.itf_dataset import ITFTargetDataset
from model.itf_net import evaluate_model
import train as main_train
from workflows.extract_and_mask import build_model_from_config, write_csv

SEEDS = (2, 4, 7, 11, 42)
FAMILIES = ("ssh_eof", "wind_stress", "sss_eof", "sst_eof")
FAMILY_LABELS = {"ssh_eof": "SSH", "wind_stress": "Wind", "sss_eof": "SSS", "sst_eof": "SST"}


def load_selected_top_k() -> dict[str, int]:
    audit = json.loads((ROOT / "outputs/topk_sweep/K_le_100_selection_audit.json").read_text(encoding="utf-8"))
    return {rec["target"]: int(rec["K"]) for rec in audit["selected"]}


def parse_region_id(source: str, group_label: str) -> str:
    pat = r"_W(\d+)_" if group_label == "Wind" else r"cluster_(\d+)_"
    m = re.search(pat, source)
    if m is None:
        raise ValueError(f"Cannot parse region from {source!r}")
    return ("W" if group_label == "Wind" else "R") + m.group(1)


def evaluate_family_and_lag(targets: list[str], top_k_map: dict[str, int], device: torch.device) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, object]] = []
    for target in targets:
        top_k = top_k_map[target]
        run_root = ROOT / "outputs/topk_sweep" / target / f"top{top_k}"
        first_cfg = json.loads((run_root / f"{target}_stable_mask_seed{SEEDS[0]}/config.json").read_text(encoding="utf-8"))
        first_args = Namespace(**first_cfg)
        train_base = main_train.build_base_dataset(first_args, "train")
        test_base = main_train.build_base_dataset(first_args, "test", train_base)
        test_ds = ITFTargetDataset(test_base, [target])
        loader = DataLoader(test_ds, batch_size=first_args.batch_size, shuffle=False)
        t_mean = torch.tensor(test_ds.target_mean, dtype=torch.float32, device=device)
        t_std = torch.tensor(test_ds.target_std, dtype=torch.float32, device=device)
        criterion = nn.HuberLoss(delta=first_args.huber_beta)

        for seed in SEEDS:
            run_dir = run_root / f"{target}_stable_mask_seed{seed}"
            cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            model = build_model_from_config(cfg, train_base, device)
            ckpt = torch.load(run_dir / f"best_{target}_model.pt", map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            orig_mask = model.source_lag_mask.detach().clone()
            groups = list(cfg["source_physical_groups"])

            full_mae = evaluate_model(model, loader, criterion, t_mean, t_std, [target])[f"raw_mae_{target}"]
            conds = []
            for fam in FAMILIES:
                sel = torch.tensor([g == fam for g in groups], device=device)
                conds.append(("source_family", fam, FAMILY_LABELS[fam], sel))
            for l_idx, (s, e) in enumerate(cfg["lag_windows"]):
                sel = torch.zeros(orig_mask.size(0), dtype=torch.bool, device=device)
                sel[l_idx] = True
                conds.append(("lag_window", f"{s}:{e}", f"{s}\u2013{e}", sel))

            for dim_name, cat, lbl, sel in conds:
                model.source_lag_mask.copy_(orig_mask)
                if dim_name == "source_family":
                    model.source_lag_mask[:, sel] = 0.0
                    rem = int((orig_mask[:, sel] > 0).sum().item())
                else:
                    model.source_lag_mask[sel, :] = 0.0
                    rem = int((orig_mask[sel, :] > 0).sum().item())
                abl_mae = evaluate_model(model, loader, criterion, t_mean, t_std, [target])[f"raw_mae_{target}"]
                delta = abl_mae - full_mae
                rows.append(
                    {
                        "target": target,
                        "seed": seed,
                        "dimension": dim_name,
                        "category": cat,
                        "label": lbl,
                        "removed_edges": rem,
                        "full_mae": full_mae,
                        "ablated_mae": abl_mae,
                        "delta_mae": delta,
                        "relative_delta_percent": 100.0 * delta / full_mae,
                    }
                )

    keys = sorted({(str(r["target"]), str(r["dimension"]), str(r["category"])) for r in rows})
    summary = []
    for target, dim_name, cat in keys:
        sub = [r for r in rows if r["target"] == target and r["dimension"] == dim_name and r["category"] == cat]
        delta = np.asarray([float(r["delta_mae"]) for r in sub])
        rel = np.asarray([float(r["relative_delta_percent"]) for r in sub])
        tcrit = float(stats.t.ppf(0.975, len(sub) - 1)) if len(sub) > 1 else 0.0
        d_m = tcrit * float(delta.std(ddof=1)) / math.sqrt(len(sub)) if len(sub) > 1 else 0.0
        r_m = tcrit * float(rel.std(ddof=1)) / math.sqrt(len(sub)) if len(sub) > 1 else 0.0
        summary.append(
            {
                "target": target,
                "dimension": dim_name,
                "category": cat,
                "label": sub[0]["label"],
                "n_seeds": len(sub),
                "removed_edges": sub[0]["removed_edges"],
                "full_mae_mean": float(np.mean([float(r["full_mae"]) for r in sub])),
                "ablated_mae_mean": float(np.mean([float(r["ablated_mae"]) for r in sub])),
                "delta_mae_mean": float(delta.mean()),
                "delta_mae_ci95_low": float(delta.mean() - d_m),
                "delta_mae_ci95_high": float(delta.mean() + d_m),
                "relative_delta_percent_mean": float(rel.mean()),
                "relative_delta_percent_ci95_low": float(rel.mean() - r_m),
                "relative_delta_percent_ci95_high": float(rel.mean() + r_m),
            }
        )
    return rows, summary


def evaluate_regions(targets: list[str], top_k_map: dict[str, int], device: torch.device) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, object]] = []
    for target in targets:
        top_k = top_k_map[target]
        run_root = ROOT / "outputs/topk_sweep" / target / f"top{top_k}"
        first_cfg = json.loads((run_root / f"{target}_stable_mask_seed{SEEDS[0]}/config.json").read_text(encoding="utf-8"))
        first_args = Namespace(**first_cfg)
        train_base = main_train.build_base_dataset(first_args, "train")
        test_base = main_train.build_base_dataset(first_args, "test", train_base)
        test_ds = ITFTargetDataset(test_base, [target])
        loader = DataLoader(test_ds, batch_size=first_args.batch_size, shuffle=False)
        t_mean = torch.tensor(test_ds.target_mean, dtype=torch.float32, device=device)
        t_std = torch.tensor(test_ds.target_std, dtype=torch.float32, device=device)
        criterion = nn.HuberLoss(delta=first_args.huber_beta)

        src_labels = list(first_cfg["source_labels"])
        src_groups = list(first_cfg["source_physical_groups"])
        orig_mask_cfg = np.asarray(first_cfg["dynamic_source_lag_mask"], dtype=np.float32)
        active_pos = np.where(orig_mask_cfg.sum(axis=0) > 0)[0]
        grouped_pos: dict[tuple[str, str], list[int]] = defaultdict(list)
        for pos in active_pos:
            grp_lbl = FAMILY_LABELS[src_groups[pos]]
            reg = parse_region_id(src_labels[pos], grp_lbl)
            grouped_pos[(grp_lbl, reg)].append(int(pos))

        for seed in SEEDS:
            run_dir = run_root / f"{target}_stable_mask_seed{seed}"
            cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            model = build_model_from_config(cfg, train_base, device)
            ckpt = torch.load(run_dir / f"best_{target}_model.pt", map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            orig_mask = model.source_lag_mask.detach().clone()
            full_mae = evaluate_model(model, loader, criterion, t_mean, t_std, [target])[f"raw_mae_{target}"]

            for (grp_lbl, reg), positions in sorted(grouped_pos.items()):
                model.source_lag_mask.copy_(orig_mask)
                model.source_lag_mask[:, positions] = 0.0
                abl_mae = evaluate_model(model, loader, criterion, t_mean, t_std, [target])[f"raw_mae_{target}"]
                delta = abl_mae - full_mae
                rows.append(
                    {
                        "target": target,
                        "seed": seed,
                        "source_group": grp_lbl,
                        "region": reg,
                        "full_mae": full_mae,
                        "ablated_mae": abl_mae,
                        "delta_mae": delta,
                        "relative_delta_percent": 100.0 * delta / full_mae,
                    }
                )

    summary = []
    for target in targets:
        t_rows = [r for r in rows if r["target"] == target]
        keys = sorted({(str(r["source_group"]), str(r["region"])) for r in t_rows})
        raw_means = {}
        for grp_lbl, reg in keys:
            sub = [r for r in t_rows if r["source_group"] == grp_lbl and r["region"] == reg]
            raw_means[(grp_lbl, reg)] = (sub, float(np.mean([float(r["delta_mae"]) for r in sub])))
        pos_total = sum(max(v, 0.0) for _, v in raw_means.values())
        for (grp_lbl, reg), (sub, d_mean) in raw_means.items():
            share = 100.0 * max(d_mean, 0.0) / pos_total if pos_total > 0 else 0.0
            summary.append(
                {
                    "target": target,
                    "source_group": grp_lbl,
                    "region": reg,
                    "n_seeds": len(sub),
                    "delta_mae_mean": d_mean,
                    "normalized_contribution_percent": share,
                }
            )
    return rows, summary


def main() -> None:
    top_k_map = load_selected_top_k()
    p = argparse.ArgumentParser(description="Evaluate family/lag and regional perturbations on K <= 100 stable-mask models.")
    p.add_argument("--mode", choices=["family-lag", "region", "both"], default="both")
    p.add_argument("--targets", nargs="+", choices=list(top_k_map), default=list(top_k_map))
    p.add_argument("--out-dir", type=Path, default=ROOT / "plot/data")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode in {"family-lag", "both"}:
        _, fam_sum = evaluate_family_and_lag(args.targets, top_k_map, device)
        write_csv(args.out_dir / "family_lag_ablation_summary.csv", fam_sum)
    if args.mode in {"region", "both"}:
        _, reg_sum = evaluate_regions(args.targets, top_k_map, device)
        write_csv(args.out_dir / "region_ablation_summary.csv", reg_sum)


if __name__ == "__main__":
    main()
