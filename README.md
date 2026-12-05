# ITFNet: Passage-Specific Indonesian Throughflow Transport Forecasting & Physical Diagnostics

Minimal, self-contained codebase and packaged datasets for:

> **Passage-Specific Influences of Wind Stress and Sea-Level Variability on Indonesian Throughflow Transport**  
> Meihua Zhao and Xiaofeng Li (*Journal of Geophysical Research: Oceans*)

---

## Code and runtime package (2026-12-05)

The source code and passage configurations are available directly in this repository.
Download the [matching runtime package](https://github.com/meihuaz/ITFNet/releases/download/code-20261205/ITF_reproducibility_20261205.zip)
for processed inputs, trained checkpoints, diagnostic data, and the manuscript files used by the verification script.
The package contains a complete project folder. Run the commands below from that folder, or copy its
`dataset/`, `outputs/`, `strait_analyses/`, and `manuscript/` directories into this checkout.
Original large ocean-product grids needed by upstream preprocessing remain external dependencies.

The bundled `manuscript/` files are a verification snapshot; their availability statements may cite
an earlier research archive. This code release does not replace that earlier archive or claim a new experiment.
The [original archive](https://github.com/meihuaz/ITFNet/releases/tag/archive-20261127-v2) remains available.

Validation on 2026-12-05 passed the existing pipeline checks for 8 passages,
40 stage-1 checkpoints, 40 selected stage-2 checkpoints, 160 source-ablation checkpoints,
model loading and forward passes, and 232 manuscript table cells. This update did not retrain models.

## Repository Layout

```text
ITF_paper_minimal_20261128/
├── passage_configs.yaml              # Unified Stage-1/Stage-2 hyperparameters & selected masks per passage
├── train.py                          # Single-entry training script for all 8 passages (--target-name)
├── model/
│   ├── itf_net.py                    # Self-contained ITFNet (masked cross-attention + lag encoders)
│   └── mask_utils.py                 # Binary YAML source-lag mask loader & validator
├── dataloader/
│   └── itf_dataset.py                # Standardized EOF features, transport anomalies & calendar context
├── baselines/
│   ├── models.py                     # LSTM, Transformer, iTransformer, PatchTST & History-only models
│   └── run_baselines.py              # Unified runner for Persistence and all 5-seed neural baselines
├── workflows/
│   ├── extract_and_mask.py           # Two-stage gradient attribution, K <= 100 mask builder & sweep runner
│   ├── evaluate_perturbations.py     # Variable-family, lag-window & regional perturbation evaluator
│   └── run_source_ablation.py        # Table 2 source-removal & unmasked ablation runner
├── plot/
│   ├── plot_all.py                   # Rebuild Figures 3, 4, 5 & Supporting Figures S1–S5 directly
│   ├── plot_figure1.py               # Figure 1 (8 transport sections & ETOPO1 bathymetry)
│   ├── figure2_submission_ready.pptx # Figure 2 editable vector architecture schematic
│   ├── plot_figure3.py               # Figure 3 (dependency counts, variable & lag shares)
│   ├── plot_figure4_and_s1_s4.py     # Figure 4 & Figures S1–S4 (regional contribution maps)
│   ├── plot_figure5.py               # Figure 5 (layer-resolved pressure, wind & Coriolis diagnostics)
│   ├── plot_figure_s5.py             # Supporting Figure S5 (physical diagnostic schematic)
│   └── data/                         # Packaged summary tables for figure reproduction
├── preprocessing/                    # Upstream cropping, section extraction & regional EOF builders
├── strait_analyses/                  # Hydrostatic pressure, channel-axis, wind & Coriolis diagnostics
├── dataset/                          # Packaged daily transports, regional EOF arrays & map coordinates
├── outputs/                          # Canonical Stage-1/Stage-2 checkpoints, masks, baselines & ablations
├── tools/
│   └── verify_pipeline.py            # End-to-end YAML config, checkpoint, forward-pass & table verification
└── manuscript/                       # English & Chinese LaTeX/PDF/Word manuscripts & Supporting Info
```

---

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt

# 1. Verify YAML configs, all 240+ checkpoints, forward passes, and all 232 manuscript table cells
python tools/verify_pipeline.py

# 2. Train ITFNet for any passage (automatically loads passage_configs.yaml)
#    Stage-1 unmasked screening run:
python train.py --target-name timor --seed 42
#    Stage-2 stable-mask run (automatically applies selected K* mask from passage_configs.yaml):
python train.py --target-name timor --use-selected-mask --seed 42

# 3. Reproduce the full two-stage screening & K <= 100 selection sweep
python workflows/extract_and_mask.py sweep --targets java makassar maluku halmahera torres timor ombai lombok

# 4. Reproduce Table 2 source-removal ablations & Figure 3/4 perturbation shares
python workflows/run_source_ablation.py
python workflows/evaluate_perturbations.py

# 5. Train or evaluate baselines
python baselines/run_baselines.py --model persistence
python baselines/run_baselines.py --model patchtst --seeds 2 4 7 11 42

# 6. Rebuild data-driven figures & compile LaTeX manuscripts
python plot/plot_all.py
powershell -File manuscript/build.ps1
```
