import argparse
import math
import os
import random
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
import yaml

from data.datasets import build_dataset, create_synthetic_replica_smoke_data
from models.vit_model import build_model


class DepthLoss(nn.Module):
    """Masked L1 + Near-Weighted Log-L1 + Inverse-Depth + SI + Multi-scale Gradient loss."""

    def __init__(
        self,
        si_weight: float = 0.5,
        grad_weight: float = 0.25,
        num_grad_scales: int = 1,
        grad_log_space: bool = False,
        l1_weight: float = 1.0,
        log_l1_weight: float = 0.0,
        near_weight_alpha: float = 0.0,
        near_weight_tau: float = 1.5,
        inv_depth_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.si_weight = float(si_weight)
        self.grad_weight = float(grad_weight)
        self.num_grad_scales = int(num_grad_scales)
        self.grad_log_space = bool(grad_log_space)
        self.l1_weight = float(l1_weight)
        self.log_l1_weight = float(log_l1_weight)
        self.near_weight_alpha = float(near_weight_alpha)
        self.near_weight_tau = max(0.1, float(near_weight_tau))
        self.inv_depth_weight = float(inv_depth_weight)

    @staticmethod
    def _single_scale_grad(
        pred: torch.Tensor, target: torch.Tensor, mask_f: torch.Tensor
    ) -> torch.Tensor:
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        mx = mask_f[:, :, :, 1:] * mask_f[:, :, :, :-1]

        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        my = mask_f[:, :, 1:, :] * mask_f[:, :, :-1, :]

        return (
            (torch.abs(dx_p - dx_t) * mx).sum() / mx.sum().clamp_min(1.0)
            + (torch.abs(dy_p - dy_t) * my).sum() / my.sum().clamp_min(1.0)
        )

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        valid = mask.bool()
        if valid.sum() == 0:
            return pred.sum() * 0.0

        p = pred[valid].float().clamp_min(1e-4)
        t = target[valid].float().clamp_min(1e-4)
        log_diff = torch.log(p) - torch.log(t)
        si_loss = torch.sqrt((log_diff ** 2).mean() - 0.85 * (log_diff.mean() ** 2) + 1e-6)

        total = self.si_weight * si_loss
        if self.l1_weight > 0.0:
            total = total + self.l1_weight * F.l1_loss(p, t)
        if self.log_l1_weight > 0.0:
            if self.near_weight_alpha > 0.0:
                w = 1.0 + self.near_weight_alpha * torch.exp(-t / self.near_weight_tau)
                log_l1 = (w * torch.abs(log_diff)).sum() / w.sum().clamp_min(1e-6)
            else:
                log_l1 = torch.abs(log_diff).mean()
            total = total + self.log_l1_weight * log_l1
        if self.inv_depth_weight > 0.0:
            inv_l1 = torch.abs((1.0 / p) - (1.0 / t)).mean()
            total = total + self.inv_depth_weight * inv_l1

        # Edge-preserving gradient loss across 1..num_grad_scales resolutions
        m_f = valid.float()
        gp = torch.log(pred.float().clamp_min(1e-4)) if self.grad_log_space else pred.float()
        gt = torch.log(target.float().clamp_min(1e-4)) if self.grad_log_space else target.float()
        grad_loss = pred.new_zeros((), dtype=torch.float32)
        for scale in range(self.num_grad_scales):
            stride = 1 << scale
            grad_loss = grad_loss + self._single_scale_grad(
                gp[:, :, ::stride, ::stride],
                gt[:, :, ::stride, ::stride],
                m_f[:, :, ::stride, ::stride],
            )
        grad_loss = grad_loss / max(self.num_grad_scales, 1)
        return total + self.grad_weight * grad_loss


def compute_temporal_consistency_loss(
    pred1: torch.Tensor,
    gt1: torch.Tensor,
    mask1: torch.Tensor,
    pred2: torch.Tensor,
    gt2: torch.Tensor,
    mask2: torch.Tensor,
    px1: torch.Tensor,
    px2: torch.Tensor,
) -> torch.Tensor:
    """Suppress frame-to-frame global scale drift and local static flicker across adjacent frames."""
    m1 = mask1.bool()
    m2 = mask2.bool()
    log_p1 = torch.log(pred1.float().clamp_min(1e-4))
    log_g1 = torch.log(gt1.float().clamp_min(1e-4))
    log_p2 = torch.log(pred2.float().clamp_min(1e-4))
    log_g2 = torch.log(gt2.float().clamp_min(1e-4))

    # 1. Per-sample global log-scale residual consistency: |(mean(log p2 - log g2)) - (mean(log p1 - log g1))|
    m1_f = m1.float()
    m2_f = m2.float()
    res1 = ((log_p1 - log_g1) * m1_f).sum(dim=(1, 2, 3)) / m1_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
    res2 = ((log_p2 - log_g2) * m2_f).sum(dim=(1, 2, 3)) / m2_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
    has_both = (m1_f.sum(dim=(1, 2, 3)) > 16) & (m2_f.sum(dim=(1, 2, 3)) > 16)
    scale_loss = torch.abs(res2 - res1)[has_both].mean() if has_both.any() else pred1.new_zeros((), dtype=torch.float32)

    # 2. Photometric-gated co-visible pixel temporal consistency
    both_m = (m1 & m2).float()
    gt_static = (torch.abs(log_g2 - log_g1) < 0.08).float()
    rgb_diff = torch.abs(px2.float() - px1.float()).mean(dim=1, keepdim=True)
    w_static = both_m * gt_static * torch.exp(-((rgb_diff / 0.25) ** 2))
    delta_pred = log_p2 - log_p1
    delta_gt = log_g2 - log_g1
    pixel_loss = (w_static * torch.abs(delta_pred - delta_gt)).sum() / w_static.sum().clamp_min(1.0)
    return scale_loss + 0.5 * pixel_loss


@torch.no_grad()
def compute_depth_metrics(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> Dict[str, float]:
    valid = mask.bool()
    if valid.sum() == 0:
        return {"abs_rel": 0.0, "rmse": 0.0, "delta1": 0.0}
    p = pred[valid].float().clamp_min(1e-4)
    t = target[valid].float().clamp_min(1e-4)
    abs_rel = (torch.abs(p - t) / t).mean().item()
    rmse = torch.sqrt(((p - t) ** 2).mean()).item()
    ratio = torch.maximum(p / t, t / p)
    delta1 = (ratio < 1.25).float().mean().item()
    return {"abs_rel": abs_rel, "rmse": rmse, "delta1": delta1}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_dtype(precision: str) -> Tuple[bool, torch.dtype]:
    if not torch.cuda.is_available() or precision == "fp32":
        return False, torch.float32
    if precision == "bf16" and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_metric: float,
    cfg: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_metric": best_metric,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "config": cfg,
        },
        path,
    )


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "abs_rel": 0.0, "rmse": 0.0, "delta1": 0.0}
    n_batches = 0
    with torch.inference_mode():
        for batch in loader:
            px = batch["pixel_values"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = model(px)
                loss = criterion(pred, depth, mask)
            m = compute_depth_metrics(pred, depth, mask)
            totals["loss"] += loss.item()
            for k, v in m.items():
                totals[k] += v
            n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in totals.items()}


def run_overfit_one_batch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    steps: int = 30,
) -> None:
    print(f"\n[Sanity Check] Overfitting a single batch for {steps} steps...")
    batch = next(iter(loader))
    px = batch["pixel_values"].to(device)
    depth = batch["depth"].to(device)
    mask = batch["valid_mask"].to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model.train()
    first_loss = None
    last_loss = None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            pred = model(px)
            loss = criterion(pred, depth, mask)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        val = loss.item()
        if first_loss is None:
            first_loss = val
        last_loss = val
        if step % 5 == 0 or step == steps - 1:
            m = compute_depth_metrics(pred.detach(), depth, mask)
            print(
                f"  step {step:02d}/{steps-1} | loss={val:.4f} | "
                f"abs_rel={m['abs_rel']:.4f} | rmse={m['rmse']:.4f} | delta1={m['delta1']:.3f}"
            )

    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"[Sanity Check] Peak VRAM allocated: {peak_mb:.1f} MB")
    print(f"[Sanity Check] Loss dropped: {first_loss:.4f} -> {last_loss:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ViT LoRA 3D/Depth Fine-Tuning Pipeline")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--overfit-one-batch", action="store_true", help="Run 1-batch overfit sanity check")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Generate synthetic Replica smoke data")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg.get("seed", 42)))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic_smoke:
        smoke_root = "data/Replica_smoke"
        scenes = list(dict.fromkeys(cfg["dataset"]["train_scenes"] + cfg["dataset"]["val_scenes"]))
        create_synthetic_replica_smoke_data(smoke_root, scenes=scenes, num_frames=8)
        cfg["dataset"]["name"] = "replica"
        cfg["dataset"]["root"] = smoke_root
        print(f"Generated synthetic Replica smoke dataset at {smoke_root!r} for scenes={scenes}")

    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]

    train_ds = build_dataset(cfg, split="train")
    val_ds = build_dataset(cfg, split="val")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(ds_cfg.get("num_workers", 2)),
        pin_memory=bool(ds_cfg.get("pin_memory", True)),
        persistent_workers=int(ds_cfg.get("num_workers", 2)) > 0,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(ds_cfg.get("num_workers", 2)),
        pin_memory=bool(ds_cfg.get("pin_memory", True)),
        persistent_workers=int(ds_cfg.get("num_workers", 2)) > 0,
    )

    model = build_model(cfg).to(device)
    print(model.parameter_summary())

    criterion = DepthLoss(
        si_weight=float(tr_cfg.get("si_weight", 0.5)),
        grad_weight=float(tr_cfg.get("grad_weight", 0.25)),
        num_grad_scales=int(tr_cfg.get("num_grad_scales", 1)),
        grad_log_space=bool(tr_cfg.get("grad_log_space", False)),
        l1_weight=float(tr_cfg.get("l1_weight", 1.0)),
        log_l1_weight=float(tr_cfg.get("log_l1_weight", 0.0)),
        near_weight_alpha=float(tr_cfg.get("near_weight_alpha", 0.0)),
        near_weight_tau=float(tr_cfg.get("near_weight_tau", 1.5)),
        inv_depth_weight=float(tr_cfg.get("inv_depth_weight", 0.0)),
    )
    temporal_weight = float(tr_cfg.get("temporal_weight", 0.0))
    save_latest = bool(tr_cfg.get("save_latest", True))
    head_lr = float(tr_cfg["lr"])
    backbone_lr = float(tr_cfg.get("backbone_lr", head_lr))
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    trainable_params = backbone_params + head_params
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=head_lr,
        weight_decay=float(tr_cfg.get("weight_decay", 1e-2)),
    )
    print(f"Optimizer LR -> backbone={backbone_lr:.2e} ({len(backbone_params)} tensors) | head={head_lr:.2e} ({len(head_params)} tensors)")

    use_amp, amp_dtype = get_amp_dtype(tr_cfg.get("precision", "bf16"))
    print(f"Device: {device} | AMP: {use_amp} ({amp_dtype}) | Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    if args.overfit_one_batch:
        run_overfit_one_batch(model, train_loader, criterion, optimizer, device, use_amp, amp_dtype)
        return

    epochs = int(tr_cfg["epochs"])
    grad_accum = int(tr_cfg.get("grad_accum_steps", 1))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(total_steps * float(tr_cfg.get("warmup_ratio", 0.1)))

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_epoch = 0
    best_delta1 = -1.0
    init_ckpt_path = tr_cfg.get("init_checkpoint")
    resume_path = args.resume or tr_cfg.get("resume_from")
    if init_ckpt_path and not resume_path and os.path.isfile(init_ckpt_path):
        ckpt = torch.load(init_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print(f"Warm-started model weights from {init_ckpt_path!r}")
    if resume_path and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_delta1 = float(ckpt.get("best_metric", -1.0))
        print(f"Resumed from {resume_path!r} at epoch {start_epoch} (best delta1={best_delta1:.4f})")

    writer = SummaryWriter(log_dir=cfg.get("log_dir", "runs/default"))
    out_dir = cfg.get("output_dir", "checkpoints/default")
    global_step = start_epoch * steps_per_epoch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_start_time = time.time()

    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for step_idx, batch in enumerate(pbar):
            px = batch["pixel_values"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = model(px)
                raw_loss = criterion(pred, depth, mask)
                if temporal_weight > 0.0 and "pixel_values_next" in batch:
                    px_n = batch["pixel_values_next"].to(device, non_blocking=True)
                    depth_n = batch["depth_next"].to(device, non_blocking=True)
                    mask_n = batch["valid_mask_next"].to(device, non_blocking=True)
                    pred_n = model(px_n)
                    loss_n = criterion(pred_n, depth_n, mask_n)
                    t_loss = compute_temporal_consistency_loss(
                        pred, depth, mask, pred_n, depth_n, mask_n, px, px_n
                    )
                    raw_loss = 0.5 * (raw_loss + loss_n) + temporal_weight * t_loss
                loss = raw_loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum

            is_update = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(train_loader))
            if is_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, float(tr_cfg.get("max_grad_norm", 1.0)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

            pbar.set_postfix(loss=f"{loss.item() * grad_accum:.4f}")

        avg_train_loss = running_loss / max(len(train_loader), 1)
        writer.add_scalar("train/loss", avg_train_loss, epoch)

        if (epoch + 1) % int(tr_cfg.get("val_every_epochs", 1)) == 0:
            val_metrics = validate(model, val_loader, criterion, device, use_amp, amp_dtype)
            for k, v in val_metrics.items():
                writer.add_scalar(f"val/{k}", v, epoch)
            print(
                f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | abs_rel={val_metrics['abs_rel']:.4f} | "
                f"rmse={val_metrics['rmse']:.4f} | delta1={val_metrics['delta1']:.3f}"
            )

            if val_metrics["delta1"] > best_delta1:
                best_delta1 = val_metrics["delta1"]
                save_checkpoint(
                    os.path.join(out_dir, "best.pt"),
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_delta1,
                    cfg,
                )

        if save_latest:
            save_checkpoint(
                os.path.join(out_dir, "latest.pt"),
                model,
                optimizer,
                scheduler,
                epoch,
                best_delta1,
                cfg,
            )

    elapsed = time.time() - train_start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )
    writer.close()
    print(
        f"Training complete in {elapsed:.1f}s. Best val delta1={best_delta1:.4f}. "
        f"Peak VRAM={peak_vram_mb:.1f} MB. Checkpoints saved to {out_dir!r}"
    )


if __name__ == "__main__":
    main()
