import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data.datasets import build_dataset
from models.inference_utils import predict_with_tta
from models.vit_model import build_model
from train import get_amp_dtype


REGRESSION_FRAMES = ("frame000360", "frame000680", "frame000960", "frame001000")

# Iter 8 promotion gate baseline thresholds
GATE_ABS_REL = 0.1138
GATE_RMSE = 0.3100
GATE_NEAR_D1 = 0.7383
GATE_FPS_SINGLE = 60.0
GATE_FPS_TTA = 40.0


def _acc(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    valid = mask.bool()
    n = int(valid.sum().item())
    if n == 0:
        return {"n": 0}
    p = pred[valid].float().clamp_min(1e-4)
    t = target[valid].float().clamp_min(1e-4)
    diff = p - t
    log_diff = torch.log(p) - torch.log(t)
    ratio = torch.maximum(p / t, t / p)
    return {
        "n": n,
        "abs_rel_sum": float((torch.abs(diff) / t).sum().item()),
        "sq_err_sum": float((diff ** 2).sum().item()),
        "log_sq_sum": float((log_diff ** 2).sum().item()),
        "log_sum": float(log_diff.sum().item()),
        "bias_sum": float(diff.sum().item()),
        "d1_sum": float((ratio < 1.25).float().sum().item()),
        "d2_sum": float((ratio < 1.25 ** 2).float().sum().item()),
    }


def _fin(acc: Dict[str, float]) -> Dict[str, float]:
    n = max(acc["n"], 1)
    log_mse = acc["log_sq_sum"] / n
    log_mean = acc["log_sum"] / n
    return {
        "pixels": int(acc["n"]),
        "abs_rel": acc["abs_rel_sum"] / n,
        "rmse": float(np.sqrt(acc["sq_err_sum"] / n)),
        "silog": float(np.sqrt(max(log_mse - log_mean ** 2, 0.0)) * 100.0),
        "bias": acc["bias_sum"] / n,
        "delta1": acc["d1_sum"] / n,
        "delta2": acc["d2_sum"] / n,
    }


def evaluate_gate(
    cfg_path: str,
    ckpt_path: str | None,
    use_tta: bool = False,
    scale_multiplier: float = 1.0,
) -> Dict:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = build_dataset(cfg, split="val")
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = build_model(cfg).to(device)
    if ckpt_path and os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    use_amp, amp_dtype = get_amp_dtype(cfg["training"].get("precision", "bf16"))
    img_sz = int(cfg["model"]["image_size"])
    dummy = torch.randn(1, 3, img_sz, img_sz, device=device)

    with torch.inference_mode():
        for _ in range(10):
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                _ = predict_with_tta(model, dummy, use_tta=use_tta)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(60):
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                _ = predict_with_tta(model, dummy, use_tta=use_tta)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    latency_ms = (dt / 60.0) * 1000.0
    fps = 60.0 / dt

    zero_acc = {k: 0.0 for k in ("n", "abs_rel_sum", "sq_err_sum", "log_sq_sum", "log_sum", "bias_sum", "d1_sum", "d2_sum")}
    overall_acc = dict(zero_acc)
    near_acc = dict(zero_acc)
    scale_ratios: List[float] = []
    reg_frames: Dict[str, Dict[str, float]] = {}

    with torch.inference_mode():
        for batch in val_loader:
            px = batch["pixel_values"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = predict_with_tta(model, px, use_tta=use_tta)
            if scale_multiplier != 1.0:
                pred = pred * scale_multiplier

            sub_all = _acc(pred, depth, mask)
            for k in overall_acc:
                overall_acc[k] += sub_all.get(k, 0.0)

            near_mask = mask.bool() & (depth >= 0.1) & (depth < 1.5)
            sub_near = _acc(pred, depth, near_mask)
            for k in near_acc:
                near_acc[k] += sub_near.get(k, 0.0)

            for i in range(px.shape[0]):
                vm = mask[i].bool()
                if vm.sum() > 0:
                    p_i = pred[i][vm].float().clamp_min(1e-4)
                    t_i = depth[i][vm].float().clamp_min(1e-4)
                    med_r = float(torch.median(p_i / t_i).item())
                    scale_ratios.append(med_r)
                    fid = str(batch["frame_id"][i])
                    if fid in REGRESSION_FRAMES:
                        f_fin = _fin(_acc(pred[i:i+1], depth[i:i+1], mask[i:i+1]))
                        f_fin["scale_ratio"] = med_r
                        reg_frames[fid] = f_fin

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    ov = _fin(overall_acc)
    ov["median_scale_ratio"] = float(np.median(scale_ratios)) if scale_ratios else 1.0
    nf = _fin(near_acc)

    fps_gate = GATE_FPS_TTA if use_tta else GATE_FPS_SINGLE
    passed = (
        ov["abs_rel"] < GATE_ABS_REL
        and ov["rmse"] < GATE_RMSE
        and nf["delta1"] > GATE_NEAR_D1
        and fps >= fps_gate
    )

    return {
        "config": cfg_path,
        "checkpoint": ckpt_path or "zero-shot",
        "use_tta": use_tta,
        "scale_multiplier": scale_multiplier,
        "overall": ov,
        "near_field": nf,
        "regression_frames": reg_frames,
        "latency_ms": latency_ms,
        "fps": fps,
        "peak_vram_mb": peak_vram_mb,
        "promotion_gate_passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Promotion Gate Evaluator on Replica office0")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--use-tta", action="store_true")
    parser.add_argument("--scale-multiplier", type=float, default=1.0)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    res = evaluate_gate(args.config, args.checkpoint, args.use_tta, args.scale_multiplier)
    ov = res["overall"]
    nf = res["near_field"]
    print(
        f"[{res['config']} | ckpt={res['checkpoint']} | TTA={res['use_tta']}]\n"
        f"  Overall   : AbsRel={ov['abs_rel']:.4f} (<{GATE_ABS_REL}) | RMSE={ov['rmse']:.4f}m (<{GATE_RMSE}) | "
        f"Delta1={ov['delta1']:.4f} | Delta2={ov['delta2']:.4f} | Scale={ov['median_scale_ratio']:.4f} | Bias={ov['bias']:+.4f}m\n"
        f"  Near<1.5m : AbsRel={nf['abs_rel']:.4f} | RMSE={nf['rmse']:.4f}m | Delta1={nf['delta1']:.4f} (>{GATE_NEAR_D1})\n"
        f"  Speed/Mem : {res['latency_ms']:.2f} ms ({res['fps']:.1f} FPS) | Peak VRAM={res['peak_vram_mb']:.1f} MB\n"
        f"  GATE      : {'PASS (PROMOTE)' if res['promotion_gate_passed'] else 'FAIL'}"
    )
    print("  Regression frames:")
    for fid in REGRESSION_FRAMES:
        f = res["regression_frames"].get(fid)
        if f:
            print(f"    {fid}: AbsRel={f['abs_rel']:.4f} | RMSE={f['rmse']:.4f}m | Delta1={f['delta1']:.4f} | Scale={f['scale_ratio']:.4f}")
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
