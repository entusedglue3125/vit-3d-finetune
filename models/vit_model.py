from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from peft import LoraConfig, get_peft_model


class _ResidualConvBlock(nn.Module):
    """Lightweight 2x 3x3 residual block for DPT-style feature fusion."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class DPTDepthHead(nn.Module):
    """Multi-scale DPT-inspired dense prediction head for ViT hidden states."""

    def __init__(
        self,
        embed_dim: int,
        features: int = 128,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
        hook_layers: Sequence[int] = (2, 5, 8, 11),
    ) -> None:
        super().__init__()
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.hook_layers = tuple(hook_layers)

        self.projects = nn.ModuleList(
            [nn.Conv2d(embed_dim, features, kernel_size=1) for _ in self.hook_layers]
        )
        self.fusions = nn.ModuleList(
            [_ResidualConvBlock(features) for _ in self.hook_layers]
        )
        self.head = nn.Sequential(
            nn.Conv2d(features, features // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(features // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor],
        patch_grid: Sequence[int],
        out_size: Sequence[int],
    ) -> torch.Tensor:
        ph, pw = patch_grid
        n_patches = ph * pw

        fused = None
        for idx, (layer_idx, proj, fusion) in enumerate(
            zip(self.hook_layers, self.projects, self.fusions)
        ):
            # hidden_states[0] is embeddings; transformer layers are 1..N
            hs = hidden_states[min(layer_idx + 1, len(hidden_states) - 1)]
            # Drop CLS (and any register tokens) from the front, keeping spatial patches
            spatial = hs[:, -n_patches:, :]
            b, _, c = spatial.shape
            feat = spatial.transpose(1, 2).reshape(b, c, ph, pw)
            feat = proj(feat)
            if idx == 0:
                fused = fusion(feat)
            else:
                target_h = ph * (2 ** min(idx, 2))
                target_w = pw * (2 ** min(idx, 2))
                feat_up = F.interpolate(feat, size=(target_h, target_w), mode="bilinear", align_corners=False)
                fused_up = F.interpolate(fused, size=(target_h, target_w), mode="bilinear", align_corners=False)
                fused = fusion(fused_up + feat_up)

        fused = F.interpolate(fused, size=tuple(out_size), mode="bilinear", align_corners=False)
        norm_depth = self.head(fused)
        return self.min_depth + (self.max_depth - self.min_depth) * norm_depth


class PoseMLPHead(nn.Module):
    """Lightweight MLP head for 6-DoF relative pose or global regression."""

    def __init__(self, embed_dim: int, out_dim: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, out_dim),
        )

    def forward(self, hidden_states: Sequence[torch.Tensor], *_: Any) -> torch.Tensor:
        cls_tok = hidden_states[-1][:, 0, :]
        return self.net(cls_tok)


def _resolve_lora_targets(model: nn.Module, requested: Sequence[str]) -> List[str]:
    """Match requested LoRA target module suffixes against actual linear layer names."""
    linear_suffixes = {
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear)
    }
    matched = [t for t in requested if t in linear_suffixes]
    if matched:
        return matched
    for fallback in (["query", "value"], ["q_proj", "v_proj"], ["qkv"]):
        hits = [t for t in fallback if t in linear_suffixes]
        if hits:
            return hits
    raise ValueError(f"Could not find LoRA target modules {requested} in {sorted(linear_suffixes)}")


class ViTFineTuneModel(nn.Module):
    """Pretrained Hugging Face ViT backbone with swappable task head and LoRA/Full/Probe modes."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        m_cfg = cfg["model"]
        self.task = cfg.get("task", "depth")
        self.mode = m_cfg.get("mode", "lora")

        self.backbone = AutoModel.from_pretrained(m_cfg["backbone"])
        if m_cfg.get("gradient_checkpointing", True) and hasattr(
            self.backbone, "gradient_checkpointing_enable"
        ):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()

        embed_dim = self.backbone.config.hidden_size
        self.patch_size = getattr(self.backbone.config, "patch_size", 16)
        num_layers = getattr(self.backbone.config, "num_hidden_layers", 12)
        hook_layers = [
            max(0, round((i + 1) * num_layers / 4) - 1) for i in range(4)
        ]

        if self.mode == "lora":
            lora_cfg = m_cfg["lora"]
            targets = _resolve_lora_targets(self.backbone, lora_cfg["target_modules"])
            peft_config = LoraConfig(
                r=int(lora_cfg["r"]),
                lora_alpha=int(lora_cfg["lora_alpha"]),
                lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
                target_modules=targets,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, peft_config)
        elif self.mode == "linear_probe":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif self.mode == "full":
            for p in self.backbone.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unsupported model.mode={self.mode!r}")

        head_cfg = m_cfg.get("head", {})
        if self.task == "depth":
            self.head = DPTDepthHead(
                embed_dim=embed_dim,
                features=int(head_cfg.get("features", 128)),
                min_depth=float(head_cfg.get("min_depth", 0.1)),
                max_depth=float(head_cfg.get("max_depth", 10.0)),
                hook_layers=hook_layers,
            )
        elif self.task == "pose":
            self.head = PoseMLPHead(embed_dim=embed_dim, out_dim=7)
        else:
            raise ValueError(f"Unsupported task={self.task!r}")

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        _, _, h, w = pixel_values.shape
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        patch_grid = (h // self.patch_size, w // self.patch_size)
        return self.head(outputs.hidden_states, patch_grid, (h, w))

    def parameter_summary(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pct = 100.0 * trainable / max(total, 1)
        return f"Trainable params: {trainable:,} / {total:,} ({pct:.2f}%)"


def build_model(cfg: Dict[str, Any]) -> ViTFineTuneModel:
    return ViTFineTuneModel(cfg)
