"""Flat runner and summarizer for Table 2 source-removal and unmasked retraining ablations."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train as main_train

EXPERIMENTS = {
    "no_mask": "ssh-sst-wind-sss",
    "no_ssh": "no-ssh",
    "no_wind": "no-wind",
    "no_sss": "no-sss",
    "no_sst": "no-sst",
}


def resolve_summary_path(output_root: Path, target: str, exp: str, seed: int) -> Path:
    if exp == "no_mask":
        canonical = ROOT / f"outputs/multiseed/{target}_seed{seed}/summary.json"
        if canonical.is_file():
            return canonical
    return output_root / target / f"{exp}_seed{seed}" / "summary.json"


def summarize_ablations(output_root: Path, seeds: tuple[int, ...]) -> None:
    rows = []
    for target in main_train.TARGETS:
        by_exp: dict[str, list[float]] = {}
        for seed in seeds:
            for exp in EXPERIMENTS:
                sp = resolve_summary_path(output_root, target, exp, seed)
                if sp.is_file():
                    data = json.loads(sp.read_text(encoding="utf-8"))
                    by_exp.setdefault(exp, []).append(float(data["final_test_target"]))
        for exp, vals in sorted(by_exp.items()):
            rows.append(
                {
                    "target": target,
                    "experiment": exp,
                    "n_seeds": len(vals),
                    "test_mae_mean": statistics.mean(vals),
                    "test_mae_sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                }
            )
    if rows:
        out_csv = output_root / "ablation_recomputed_summary.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {out_csv}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run unmasked and leave-one-source-out retraining ablations under K <= 100 fixed_binary masks."
    )
    p.add_argument("--config-yaml", default=str(main_train.CONFIG_YAML_PATH))
    p.add_argument("--targets", nargs="+", choices=main_train.TARGETS, default=list(main_train.TARGETS))
    p.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS)[1:])
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs/ablations")
    p.add_argument("--skip-completed", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    cfg = main_train.load_passage_configs(args.config_yaml)
    seeds = tuple(args.seeds or cfg["common"]["seeds"])
    passages_cfg = cfg["passages"]

    for target in args.targets:
        mask_yaml = ROOT / str(passages_cfg[target]["mask_yaml"])
        for exp in args.experiments:
            for seed in seeds:
                save_dir = (
                    ROOT / f"outputs/multiseed/{target}_seed{seed}"
                    if exp == "no_mask"
                    else args.output_root / target / f"{exp}_seed{seed}"
                )
                if args.skip_completed and (save_dir / "summary.json").is_file():
                    continue
                cli = [
                    "--config-yaml", str(args.config_yaml),
                    "--target-name", target,
                    "--source-mode", EXPERIMENTS[exp],
                    "--seed", str(seed),
                    "--save-dir", str(save_dir),
                ]
                if exp != "no_mask":
                    cli.extend(["--causal-prior-yaml", str(mask_yaml)])
                main_train.main(default_target=target, argv=cli)

    summarize_ablations(args.output_root, seeds)


if __name__ == "__main__":
    main()
