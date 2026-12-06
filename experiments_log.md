# ViT + LoRA Fine-Tuning Experiment Log

Target Metric: `val_delta1 > 0.704` (70.4%) on held-out Replica validation split.
Hardware Limits: `< 8 GB VRAM`, `< 16 GB RAM`.

| Iter | Hypothesis / Change | Peak VRAM | val_abs_rel | val_rmse | val_delta1 | Status (Keep/Revert) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | Baseline (DINOv2-base + DPT head, LoRA r=8, lr=3e-4, 4 epochs, bf16) | 720.5 MB allocated / 1452 MiB nvidia-smi | 0.2021 | 0.4768 | 0.711 | Keep (SUCCESS) |
| 1 | Tier 1: random_crop + ColorJitter + lr=2e-4 + wd=0.05 + 8 epochs | 1058.9 MB allocated / 1827 MiB nvidia-smi | 0.1673 | 0.4096 | 0.775 | Keep |
| 2 | Tier 3: DPTDepthHeadV2 (multi-scale reassemble + RGB edge stem + fp32 log-depth) | 1198.9 MB allocated / 1650 MiB nvidia-smi | 0.1310 | 0.3257 | 0.851 | Keep |
| 3 | Data Diversity: Expand Replica train scenes 2 -> 7 rooms/offices (14,000 frames), bs=8, 5 epochs | 2023.2 MB allocated | 0.1164 | 0.3085 | 0.854 | Keep |
| 4 | DPTDepthHeadV3 (CLS readout + scale_head) + Log-L1 + 4-scale log-grad (224px) | 2048.8 MB allocated | 0.1258 | 0.3234 | 0.822 | Revert (scale_head memorized room identity; kept 0.9853 aligned & 4-scale grad insight) |
| 5 | 336px + LoRA r=16 (q/k/v/dense) + dpt_v2 + Log-L1 + 4-scale log-grad (stopped at Ep 3) | ~2672 MiB nvidia-smi | 0.1497 | 0.3874 | 0.697 | Revert (catastrophic room overfitting: train=0.992-0.999, office0=0.697; motivated Diff-LR + scale aug) |
| 6 | Diff-LR (3e-5/2e-4) + LoRA r=8 (dropout=0.15) + restored aug + scale_range [0.7,1.0] (224px) | 2023.2 MB allocated | 0.1162 | 0.3041 | 0.848 | Revert delta1 (-0.006 vs 0.854; best RMSE=0.3041, AbsRel=0.1162, med d1=0.9604; drop scale_range for Iter 7 336px) |
| 7 | 336px + Diff-LR (4e-5/2e-4) + LoRA r=8 (dropout=0.15) + color/crop aug without scale_range (stopped Ep 3) | 2658 MiB nvidia-smi | 0.1530 | 0.3940 | 0.708 | Revert (without scale aug, 336px memorized train rooms 0.993-0.999 -> office0 gt/pred=1.118) |
| 8 | Symmetric canonical scale aug [0.78, 1.22] + Diff-LR (2.5e-5/2e-4) + wd=0.1 + 4-scale log-grad + Log-L1 (224px) | 2023.2 MB allocated | 0.1137 | 0.2930 | 0.867 | Keep (NEW BEST: broke room-scale trap, RMSE < 0.30m) |
| 9 | Scale Iter 8 recipe to 336px (Diff-LR 3e-5/2e-4, scale [0.78, 1.22], LoRA r=8) | 2239.1 MB allocated | 0.1280 | 0.3299 | 0.846 | Revert to Iter 8 (peaked Ep 2; >3.0m=0.966 & worst5%=0.478, then overfit 7 static rooms at 336px) |
