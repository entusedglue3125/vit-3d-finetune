import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data.datasets import build_dataset
from models.vit_model import build_model
from train import compute_depth_metrics, get_amp_dtype


def _denormalize_image(tensor: torch.Tensor, mean, std) -> np.ndarray:
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std, dtype=np.float32) + np.array(mean, dtype=np.float32)
    return np.clip(img, 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate & visualize ViT Depth model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint")
    parser.add_argument("--output-dir", type=str, default="eval_outputs")
    parser.add_argument("--num-vis", type=int, default=6, help="Number of side-by-side PNGs to save")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Evaluate on synthetic smoke data")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.synthetic_smoke:
        cfg["dataset"]["name"] = "replica"
        cfg["dataset"]["root"] = "data/Replica_smoke"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = build_dataset(cfg, split="val")
    val_loader = DataLoader(val_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=False)

    model = build_model(cfg).to(device)
    ckpt_path = args.checkpoint or os.path.join(cfg["output_dir"], "best.pt")
    if ckpt_path and os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint: {ckpt_path!r} (epoch {ckpt.get('epoch', '?')})")
    else:
        print(f"Warning: checkpoint {ckpt_path!r} not found; evaluating initialized weights.")

    model.eval()
    use_amp, amp_dtype = get_amp_dtype(cfg["training"].get("precision", "bf16"))
    os.makedirs(args.output_dir, exist_ok=True)

    totals = {"abs_rel": 0.0, "rmse": 0.0, "delta1": 0.0}
    n_batches = 0
    saved = 0
    vis_indices = (
        set(np.linspace(0, len(val_ds) - 1, num=min(args.num_vis, len(val_ds)), dtype=int).tolist())
        if args.num_vis > 0 and len(val_ds) > 0
        else set()
    )
    sample_idx = 0

    with torch.inference_mode():
        for batch in val_loader:
            px = batch["pixel_values"].to(device)
            depth = batch["depth"].to(device)
            mask = batch["valid_mask"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = model(px)

            m = compute_depth_metrics(pred, depth, mask)
            for k in totals:
                totals[k] += m[k]
            n_batches += 1

            for i in range(px.shape[0]):
                if sample_idx in vis_indices:
                    rgb_vis = _denormalize_image(px[i], val_ds.mean, val_ds.std)
                    gt_np = depth[i, 0].cpu().numpy()
                    pred_np = pred[i, 0].float().cpu().numpy()
                    vmax = float(max(gt_np.max(), pred_np.max(), 1.0))

                    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                    axes[0].imshow(rgb_vis)
                    axes[0].set_title("Input RGB")
                    axes[1].imshow(gt_np, cmap="turbo", vmin=0, vmax=vmax)
                    axes[1].set_title("Ground Truth Depth (m)")
                    axes[2].imshow(pred_np, cmap="turbo", vmin=0, vmax=vmax)
                    axes[2].set_title("Predicted Depth (m)")
                    for ax in axes:
                        ax.axis("off")

                    out_file = os.path.join(
                        args.output_dir, f"{batch['scene'][i]}_{batch['frame_id'][i]}.png"
                    )
                    plt.tight_layout()
                    plt.savefig(out_file, dpi=150)
                    plt.close(fig)
                    saved += 1
                sample_idx += 1

    avg = {k: v / max(n_batches, 1) for k, v in totals.items()}
    print(
        f"Validation Metrics -> AbsRel: {avg['abs_rel']:.4f} | "
        f"RMSE: {avg['rmse']:.4f} | delta1: {avg['delta1']:.3f}"
    )
    print(f"Saved {saved} side-by-side visualizations to {args.output_dir!r}")


if __name__ == "__main__":
    main()
