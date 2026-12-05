"""Flat pipeline for Stage-1 unmasked training, gradient attribution, K <= 100 mask building, and Stage-2 selection."""
from __future__ import annotations

from argparse import Namespace
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataloader.itf_dataset import ITFTargetDataset
from model.itf_net import ITFNet
import train as main_train


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def build_model_from_config(config: dict[str, object], train_base, device: torch.device) -> ITFNet:
    return ITFNet(
        input_feature_dim=train_base.input_feature_dim,
        time_feature_dim=train_base.time_features.shape[1],
        context_length=int(config["input_window"]),
        horizon=int(config["output_window"]),
        target_feature_indices=config["target_feature_indices"],
        source_indices=config["source_indices"],
        source_lag_mask=config.get("dynamic_source_lag_mask"),
        target_names=config["target_labels"],
        lag_windows=[tuple(w) for w in config["lag_windows"]],
        time_hidden_dim=int(config.get("time_hidden_dim", 32)),
        time_embedding_dim=int(config.get("time_embedding_dim", 16)),
        d_model=int(config["d_model"]),
        nhead=int(config["nhead"]),
        num_layers=int(config["num_layers"]),
        dim_feedforward=int(config["dim_feedforward"]),
        dropout=float(config["dropout"]),
        input_dropout=float(config.get("input_dropout", 0.0)),
        attention_edge_init=float(config.get("attention_edge_init", 0.0)),
        attention_gate_mode=str(config.get("attention_gate_mode", "fixed_binary")),
        target_history_query=bool(config.get("target_history_query", True)),
        temporal_encoder_type=str(config.get("temporal_encoder_type", "lstm")),
        use_lag_stat_features=bool(config.get("use_lag_stat_features", True)),
        target_head_mode=str(config.get("target_head_mode", "target_specific")),
    ).to(device)


def cmd_extract(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    target = args.target or config["target_labels"][0]
    cfg_args = Namespace(**config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_base = main_train.build_base_dataset(cfg_args, "train")
    eval_base = train_base if args.split == "train" else main_train.build_base_dataset(cfg_args, args.split, train_base)
    eval_ds = ITFTargetDataset(eval_base, [target])
    loader = DataLoader(eval_ds, batch_size=int(config["batch_size"]), shuffle=False)

    model = build_model_from_config(config, train_base, device)
    ckpt = torch.load(run_dir / f"best_{target}_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    src_indices = list(config["source_indices"])
    src_labels = list(config["source_labels"])
    src_groups = list(config["source_physical_groups"])
    lag_windows = [tuple(w) for w in config["lag_windows"]]

    abs_sums = np.zeros((len(lag_windows), len(src_indices)), dtype=np.float64)
    signed_sums = np.zeros((len(lag_windows), len(src_indices)), dtype=np.float64)
    n_samples = 0

    for batch in loader:
        inputs = batch[0].to(device).detach().requires_grad_(True)
        time_feat = batch[1].to(device)
        with torch.backends.cudnn.flags(enabled=False):
            preds = model(inputs, time_feat)
            grad = torch.autograd.grad(preds.sum(), inputs)[0].detach().cpu().numpy()
        src_grad = grad[:, :, src_indices]
        for l_idx, (start, end) in enumerate(lag_windows):
            w_grad = src_grad[:, -end:] if start == 0 else src_grad[:, -end:-start]
            abs_sums[l_idx] += np.abs(w_grad).mean(axis=1).sum(axis=0)
            signed_sums[l_idx] += w_grad.mean(axis=1).sum(axis=0)
        n_samples += inputs.size(0)

    abs_mean = abs_sums / max(n_samples, 1)
    signed_mean = signed_sums / max(n_samples, 1)
    max_score = max(float(abs_mean.max()), 1e-12)
    norm_scores = abs_mean / max_score

    flat_edges = []
    for l_idx, (start, end) in enumerate(lag_windows):
        for s_pos, (s_idx, s_lbl, s_grp) in enumerate(zip(src_indices, src_labels, src_groups)):
            flat_edges.append(
                {
                    "target": target,
                    "source": s_lbl,
                    "source_index": s_idx,
                    "source_physical_group": s_grp,
                    "lag_start": start,
                    "lag_end": end,
                    "lag_label": f"{start}:{end}",
                    "mean_abs_grad": float(abs_mean[l_idx, s_pos]),
                    "mean_signed_grad": float(signed_mean[l_idx, s_pos]),
                    "normalized_score": float(norm_scores[l_idx, s_pos]),
                }
            )
    flat_edges.sort(key=lambda r: float(r["normalized_score"]), reverse=True)
    for rank, row in enumerate(flat_edges, 1):
        row["rank_per_target"] = rank
        row["selected"] = rank <= args.top_k

    out_csv = run_dir / f"gradient_causal_edges_{args.split}_{target}.csv"
    write_csv(out_csv, flat_edges)
    print(f"Wrote {out_csv}")


def cmd_summarize(args: argparse.Namespace) -> int:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    n_runs = len(args.run_dirs)
    for rdir in args.run_dirs:
        csv_path = Path(rdir) / f"gradient_causal_edges_{args.split}_{args.target}.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                grouped[(row["source"], row["lag_label"])].append(row)

    summary_rows = []
    for (source, lag_lbl), items in grouped.items():
        ranks = [int(float(r["rank_per_target"])) for r in items]
        scores = [float(r["normalized_score"]) for r in items]
        signed = [float(r["mean_signed_grad"]) for r in items]
        sel_count = sum(rk <= args.rank_top_k for rk in ranks)
        sel_freq = sel_count / max(n_runs, 1)
        pos = sum(v > 0 for v in signed)
        neg = sum(v < 0 for v in signed)
        sign_cons = max(pos, neg) / max(len(signed), 1)
        mean_score = float(np.mean(scores))
        stable = (
            sel_freq >= args.min_selection_frequency
            and mean_score >= args.min_gradient_strength
            and sign_cons >= args.min_sign_consistency
        )
        first = items[0]
        summary_rows.append(
            {
                "target": args.target,
                "source": source,
                "source_physical_group": first["source_physical_group"],
                "lag_start": first["lag_start"],
                "lag_end": first["lag_end"],
                "lag_label": lag_lbl,
                "selection_frequency": sel_freq,
                "mean_normalized_score": mean_score,
                "sign_consistency": sign_cons,
                "stable_selected": stable,
            }
        )
    summary_rows.sort(key=lambda r: (not bool(r["stable_selected"]), -float(r["mean_normalized_score"])))
    out_csv = Path(args.out_csv)
    write_csv(out_csv, summary_rows)
    retained = sum(bool(r["stable_selected"]) for r in summary_rows)
    print(f"Wrote {out_csv} (retained={retained})")
    return retained


def cmd_build_mask(args: argparse.Namespace) -> None:
    with Path(args.stable_edges_csv).open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("target") == args.target]
    by_src: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        is_stable = str(r.get("stable_selected", "")).lower() in {"true", "1", "yes"}
        if not is_stable:
            by_src[r["source"]].append(r["lag_label"])

    lines = [
        f'name: {json.dumps(f"stable_edge_mask_{args.target}")}',
        f"target: {json.dumps(args.target)}",
        f"created_from: {json.dumps(str(args.stable_edges_csv))}",
        'mode: "exclude-nonstable"',
        "excluded_edges:" if by_src else "excluded_edges: []",
    ]
    for src in sorted(by_src):
        lines.extend(["  -", f"    source: {json.dumps(src)}", f"    target: {json.dumps(args.target)}", "    lag_windows:"])
        for lw in sorted(by_src[src]):
            lines.append(f"      - {json.dumps(lw)}")
    lines.extend(["downgraded_edges: []", "notes: []"])
    out_path = Path(args.out_yaml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


def cmd_sweep(args: argparse.Namespace) -> None:
    """Run two-stage unmasked training -> gradient extraction -> K <= 100 mask sweep & selection."""
    cfg = main_train.load_passage_configs(args.config_yaml)
    seeds = args.seeds or list(cfg["common"]["seeds"])
    k_grid = args.k_grid or list(cfg["screening"]["candidate_top_k"])
    scr = cfg["screening"]

    for target in args.targets:
        unmasked_dirs = [REPO_ROOT / f"outputs/multiseed/{target}_seed{s}" for s in seeds]
        # 1. Stage-1 unmasked training + validation gradient attribution
        for seed, udir in zip(seeds, unmasked_dirs):
            if not (args.skip_completed and (udir / "summary.json").is_file()):
                main_train.main(
                    default_target=target,
                    argv=["--config-yaml", str(args.config_yaml), "--target-name", target, "--seed", str(seed), "--save-dir", str(udir)],
                )
            grad_csv = udir / f"gradient_causal_edges_val_{target}.csv"
            if not (args.skip_completed and grad_csv.is_file()):
                cmd_extract(Namespace(run_dir=str(udir), split="val", target=target, top_k=max(k_grid)))

        # 2. Stage-2 stable mask construction + K <= 100 sweep
        best_val, best_k = float("inf"), None
        for top_k in k_grid:
            k_dir = REPO_ROOT / f"outputs/topk_sweep/{target}/top{top_k}"
            edges_csv = k_dir / f"stable_gradient_causal_edges_val_{target}.csv"
            mask_yaml = k_dir / f"stable_edge_mask_round1_{target}.yaml"
            retained = cmd_summarize(
                Namespace(
                    run_dirs=[str(d) for d in unmasked_dirs],
                    target=target,
                    split="val",
                    rank_top_k=top_k,
                    min_selection_frequency=float(scr["min_selection_frequency"]),
                    min_gradient_strength=float(scr["min_gradient_strength"]),
                    min_sign_consistency=float(scr["min_sign_consistency"]),
                    out_csv=str(edges_csv),
                )
            )
            if retained == 0:
                continue
            cmd_build_mask(Namespace(stable_edges_csv=str(edges_csv.relative_to(REPO_ROOT)), target=target, out_yaml=str(mask_yaml)))
            if not args.train_masked:
                continue
            val_maes, test_maes = [], []
            for seed in seeds:
                mdir = k_dir / f"{target}_stable_mask_seed{seed}"
                if not (args.skip_completed and (mdir / "summary.json").is_file()):
                    main_train.main(
                        default_target=target,
                        argv=[
                            "--config-yaml", str(args.config_yaml),
                            "--target-name", target,
                            "--causal-prior-yaml", str(mask_yaml),
                            "--seed", str(seed),
                            "--save-dir", str(mdir),
                        ],
                    )
                sdata = json.loads((mdir / "summary.json").read_text(encoding="utf-8"))
                val_maes.append(float(sdata["final_val_target"]))
                test_maes.append(float(sdata["final_test_target"]))
            mean_val = statistics.mean(val_maes)
            mean_test = statistics.mean(test_maes)
            print(f"  [{target}] K={top_k:3d} (k={retained:3d}) -> val_MAE={mean_val:.4f} Sv, test_MAE={mean_test:.4f} Sv")
            if mean_val < best_val:
                best_val, best_k = mean_val, top_k
        if best_k is not None:
            print(f"Selected K*={best_k} for {target} (5-seed val_MAE={best_val:.4f} Sv)")


def main() -> None:
    p = argparse.ArgumentParser(description="Gradient attribution extraction, stability summarization, mask builder, and K <= 100 sweep.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--run-dir", required=True)
    p_ext.add_argument("--split", choices=["train", "val", "test"], default="val")
    p_ext.add_argument("--target", default=None)
    p_ext.add_argument("--top-k", type=int, default=60)
    p_ext.set_defaults(func=cmd_extract)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--run-dirs", nargs="+", required=True)
    p_sum.add_argument("--target", required=True)
    p_sum.add_argument("--split", default="val")
    p_sum.add_argument("--rank-top-k", type=int, required=True)
    p_sum.add_argument("--min-selection-frequency", type=float, default=0.6)
    p_sum.add_argument("--min-gradient-strength", type=float, default=0.0)
    p_sum.add_argument("--min-sign-consistency", type=float, default=0.0)
    p_sum.add_argument("--out-csv", required=True)
    p_sum.set_defaults(func=cmd_summarize)

    p_msk = sub.add_parser("build-mask")
    p_msk.add_argument("--stable-edges-csv", required=True)
    p_msk.add_argument("--target", required=True)
    p_msk.add_argument("--out-yaml", required=True)
    p_msk.set_defaults(func=cmd_build_mask)

    p_swp = sub.add_parser("sweep")
    p_swp.add_argument("--config-yaml", default=str(main_train.CONFIG_YAML_PATH))
    p_swp.add_argument("--targets", nargs="+", choices=main_train.TARGETS, default=list(main_train.TARGETS))
    p_swp.add_argument("--seeds", nargs="+", type=int, default=None)
    p_swp.add_argument("--k-grid", nargs="+", type=int, default=None)
    p_swp.add_argument("--train-masked", action=argparse.BooleanOptionalAction, default=True)
    p_swp.add_argument("--skip-completed", action=argparse.BooleanOptionalAction, default=True)
    p_swp.set_defaults(func=cmd_sweep)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
