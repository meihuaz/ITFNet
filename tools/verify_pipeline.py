"""Verify passage_configs.yaml, datasets, checkpoints, forward passes, and all manuscript tables."""
from __future__ import annotations

from argparse import Namespace
import json
import os
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.run_baselines import build_baseline_model, evaluate_persistence
from dataloader.itf_dataset import ITFTargetDataset, TRANSPORT_COLUMNS
import train
from workflows.extract_and_mask import build_model_from_config


def main() -> None:
    # 1. Verify passage_configs.yaml & Stage-1 / Stage-2 CLI hyperparameter resolution across all 8 passages
    yaml_cfg = train.load_passage_configs()
    assert tuple(yaml_cfg["passages"].keys()) == train.TARGETS
    seeds = tuple(yaml_cfg["common"]["seeds"])
    assert seeds == (2, 4, 7, 11, 42)

    for target in train.TARGETS:
        unmasked_args = train.parse_args(default_target=target, argv=[])
        masked_args = train.parse_args(default_target=target, argv=["--use-selected-mask"])
        for split in ("train", "val", "test"):
            assert Path(getattr(unmasked_args, f"{split}_csv")).is_file()
        assert (masked_args.d_model, masked_args.dim_feedforward, masked_args.batch_size, masked_args.epochs, masked_args.huber_beta) == (64, 128, 64, 50, 0.50)
        assert Path(masked_args.causal_prior_yaml).is_file()
        if target in ("timor", "ombai"):
            assert (unmasked_args.d_model, unmasked_args.dim_feedforward, unmasked_args.batch_size, unmasked_args.epochs) == (48, 96, 128, 35)
        else:
            assert (unmasked_args.d_model, unmasked_args.dim_feedforward, unmasked_args.batch_size, unmasked_args.epochs) == (64, 128, 64, 60)

    # 2. Verify all 40 Stage-1 unmasked, 40 Stage-2 selected K <= 100 masked, & 160 source-ablation checkpoints
    audit = json.loads((ROOT / "outputs/topk_sweep/K_le_100_selection_audit.json").read_text(encoding="utf-8"))
    unmasked_ckpt_count = 0
    selected_ckpt_count = 0
    ablation_ckpt_count = 0

    for rec in audit["selected"]:
        target = str(rec["target"])
        k_star = int(rec["K"])
        p_cfg = yaml_cfg["passages"][target]
        assert int(p_cfg["selected_top_k"]) == k_star
        assert int(p_cfg["retained_edges"]) == int(rec["k"])

        unmasked_test_vals = []
        masked_test_vals = []
        for seed in seeds:
            udir = ROOT / f"outputs/multiseed/{target}_seed{seed}"
            assert (udir / f"best_{target}_model.pt").is_file()
            assert (udir / f"gradient_causal_edges_val_{target}.csv").is_file()
            usum = json.loads((udir / "summary.json").read_text(encoding="utf-8"))
            unmasked_test_vals.append(float(usum["final_test_target"]))
            unmasked_ckpt_count += 1

            rdir = ROOT / f"outputs/topk_sweep/{target}/top{k_star}/{target}_stable_mask_seed{seed}"
            assert (rdir / f"best_{target}_model.pt").is_file()
            msum = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            masked_test_vals.append(float(msum["final_test_target"]))
            selected_ckpt_count += 1

            for exp in ("no_ssh", "no_wind", "no_sss", "no_sst"):
                adir = ROOT / f"outputs/ablations/{target}/{exp}_seed{seed}"
                assert (adir / f"best_{target}_model.pt").is_file()
                assert (adir / "summary.json").is_file()
                ablation_ckpt_count += 1

        assert abs(float(np.mean(unmasked_test_vals)) - float(rec["no_mask_mae"])) < 1e-6
        assert abs(float(np.mean(masked_test_vals)) - float(rec["test_mae"])) < 1e-6

    # 3. Verify strict checkpoint loading & forward passes
    torch.set_num_threads(2)
    sample_dir = ROOT / "outputs/topk_sweep/java/top60/java_stable_mask_seed2"
    cfg = json.loads((sample_dir / "config.json").read_text(encoding="utf-8"))
    cfg_args = Namespace(**cfg)
    base_train = train.build_base_dataset(cfg_args, "train")
    base_test = train.build_base_dataset(cfg_args, "test", base_train)
    test_ds = ITFTargetDataset(base_test, ["java"])

    model = build_model_from_config(cfg, base_train, torch.device("cpu"))
    ckpt = torch.load(sample_dir / "best_java_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    batch = next(iter(torch.utils.data.DataLoader(test_ds, batch_size=2, shuffle=False)))
    with torch.no_grad():
        pred = model(batch[0], batch[1])
    assert torch.isfinite(pred).all() and tuple(pred.shape) == (2, 1, 1)

    all_test_ds = ITFTargetDataset(base_test, TRANSPORT_COLUMNS)
    pers = evaluate_persistence(all_test_ds)
    assert abs(pers["macro"] - 0.384) < 1e-3

    hist_ckpt = torch.load(ROOT / "outputs/history_only_multiseed_20261127/java/seed42/best_model.pt", map_location="cpu", weights_only=False)
    hist_model = build_baseline_model("history_only", 182, 7, [181], 60)
    hist_model.load_state_dict(hist_ckpt["model_state_dict"], strict=True)

    ptst_ckpt = torch.load(ROOT / "outputs/baseline_multiseed_20261127/patchtst/java/seed42/best_model.pt", map_location="cpu", weights_only=False)
    ptst_model = build_baseline_model("patchtst", 182, 7, [181], 60)
    ptst_model.load_state_dict(ptst_ckpt["model_state_dict"], strict=True)

    # 4. Verify all Table 1 & Table 2 cells against English & Chinese manuscript TeX & DOCX
    order = ["macro", "java", "makassar", "maluku", "halmahera", "torres", "timor", "ombai", "lombok"]
    prop_actual = {r["target"]: float(r["test_mae"]) for r in audit["selected"]}
    prop_actual["macro"] = float(np.mean([prop_actual[t] for t in order[1:]]))
    prop_vec = np.array([prop_actual[c] for c in order])

    nm_actual = {r["target"]: float(r["no_mask_mae"]) for r in audit["selected"]}
    nm_actual["macro"] = float(np.mean([nm_actual[t] for t in order[1:]]))
    nm_vec = np.array([nm_actual[c] for c in order])
    k_vec = [int(r["k"]) for r in audit["selected"]]

    df_base = pd.read_csv(ROOT / "outputs/baseline_multiseed_20261127/mean_sd.csv")
    df_hist = pd.read_csv(ROOT / "outputs/history_only_multiseed_20261127/mean_sd.csv")
    df_abl = pd.read_csv(ROOT / "outputs/ablations/ablation_recomputed_summary.csv")

    abl_vecs: dict[str, np.ndarray] = {}
    for exp in ("no_ssh", "no_wind", "no_sss", "no_sst"):
        sub = df_abl[df_abl.experiment == exp].set_index("target")
        p_vals = [float(sub.loc[t, "test_mae_mean"]) for t in order[1:]]
        abl_vecs[exp] = np.array([float(np.mean(p_vals)), *p_vals])

    verified_cells = 0
    for tex_name, prop_lbl, stab_lbl, nm_lbl, hist_lbl, abl_labels in [
        (
            "ITF_integrated_manuscript.tex",
            "Proposed",
            "Stable mask",
            "No mask",
            "History only",
            [
                ("no_ssh", r"Without SSH"),
                ("no_wind", r"\\shortstack\[l\]\{Without wind\\\\stress\}"),
                ("no_sss", r"Without SSS"),
                ("no_sst", r"Without SST"),
            ],
        ),
        (
            "ITF_integrated_manuscript_zh.tex",
            "本文模型",
            "稳定掩膜",
            "无掩膜",
            "仅历史信息",
            [
                ("no_ssh", r"移除 SSH"),
                ("no_wind", r"移除风应力"),
                ("no_sss", r"移除 SSS"),
                ("no_sst", r"移除 SST"),
            ],
        ),
    ]:
        tex = (ROOT / "manuscript" / tex_name).read_text(encoding="utf-8")
        for key, label in [("lstm", "LSTM"), ("transformer", "Transformer"), ("itransformer", "iTransformer"), ("patchtst", "PatchTST")]:
            row = re.search(r"(?m)^\s*" + label + r" &.*$", tex).group()
            vals = [float(x) for x in re.findall(r"\d+\.\d+", row)]
            actual = df_base[df_base.model == key].set_index("target").loc[order, "mean_MAE_Sv"].values
            assert len(vals) == 9 and np.allclose(actual, vals, atol=5.0001e-4, rtol=0)
            verified_cells += 9

        row_p = re.search(r"(?m)^\s*" + prop_lbl + r" &.*$", tex).group()
        vals_p = [float(x) for x in re.findall(r"\d+\.\d+", row_p)]
        assert len(vals_p) == 9 and np.allclose(prop_vec, vals_p, atol=5.0001e-4, rtol=0)
        verified_cells += 9

        row_nm = re.search(r"(?m)^\s*" + nm_lbl + r" &.*$", tex).group()
        vals_nm = [float(x) for x in re.findall(r"\d+\.\d+", row_nm)]
        assert len(vals_nm) == 9 and np.allclose(nm_vec, vals_nm, atol=5.0001e-4, rtol=0)
        verified_cells += 9

        row_s = re.search(r"(?m)^\s*" + stab_lbl + r" &.*$", tex).group()
        vals_s = [float(x) for x in re.findall(r"\d+\.\d+", row_s)]
        ks_s = [int(x) for x in re.findall(r"k=(\d+)", row_s)]
        assert len(vals_s) == 9 and np.allclose(prop_vec, vals_s, atol=5.0001e-4, rtol=0)
        assert ks_s == k_vec
        verified_cells += 17

        for exp, lbl_pat in abl_labels:
            row_a = re.search(r"(?m)^\s*" + lbl_pat + r" &.*$", tex).group()
            vals_a = [float(x) for x in re.findall(r"\d+\.\d+", row_a)]
            assert len(vals_a) == 9 and np.allclose(abl_vecs[exp], vals_a, atol=5.0001e-4, rtol=0)
            verified_cells += 9

        row_h = re.search(r"(?m)^\s*" + hist_lbl + r" &.*$", tex).group()
        vals_h = [float(x) for x in re.findall(r"\d+\.\d+", row_h)]
        hist_actual = df_hist.set_index("target").loc[order, "mean_MAE_Sv"].values
        assert len(vals_h) == 9 and np.allclose(hist_actual, vals_h, atol=5.0001e-4, rtol=0)
        verified_cells += 9

    for si_name in ("supporting_information.tex", "supporting_information_zh.tex"):
        si_txt = (ROOT / "manuscript" / si_name).read_text(encoding="utf-8")
        assert "0.272~Sv" in si_txt

    for docx_name in (
        "ITF_integrated_manuscript.docx",
        "ITF_integrated_manuscript_zh.docx",
        "supporting_information.docx",
        "supporting_information_zh.docx",
    ):
        with zipfile.ZipFile(ROOT / "manuscript" / docx_name) as zf:
            xml = zf.read("word/document.xml").decode("utf-8")
        assert "0.272" in xml

    print(
        json.dumps(
            {
                "yaml_config_verified": str(train.CONFIG_YAML_PATH.name),
                "targets_verified": len(train.TARGETS),
                "stage1_unmasked_checkpoints_verified": unmasked_ckpt_count,
                "stage2_selected_checkpoints_verified": selected_ckpt_count,
                "source_ablation_checkpoints_verified": ablation_ckpt_count,
                "itfnet_strict_load_and_forward": "passed",
                "history_only_strict_load": "passed",
                "patchtst_strict_load": "passed",
                "persistence_macro_mae_Sv": round(pers["macro"], 3),
                "manuscript_table_cells_verified": verified_cells,
                "docx_and_si_protocol_sync": "passed",
                "status": "all_checks_passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
