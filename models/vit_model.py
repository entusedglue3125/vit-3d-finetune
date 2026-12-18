import math
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForDepthEstimation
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
        pixel_values: Optional[torch.Tensor] = None,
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


def _make_group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Create GroupNorm with the largest valid group count <= max_groups."""
    groups = min(max_groups, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=num_channels)


class _ResidualConvBlockGN(nn.Module):
    """Lightweight 2x 3x3 residual block with GroupNorm + GELU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            _make_group_norm(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            _make_group_norm(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class DPTDepthHeadV2(nn.Module):
    """Multi-scale DPT Reassemble + progressive RGB-guided conv upsampling + fp32 log-depth head."""

    def __init__(
        self,
        embed_dim: int,
        features: int = 128,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
        hook_layers: Sequence[int] = (2, 5, 8, 11),
    ) -> None:
        super().__init__()
        if len(hook_layers) != 4:
            raise ValueError(f"DPTDepthHeadV2 expects 4 hook_layers, got {hook_layers}")
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.log_depth_ratio = math.log(self.max_depth / self.min_depth)
        self.hook_layers = tuple(hook_layers)

        mid_ch = max(32, features // 2)
        low_ch = max(16, features // 4)

        self.projects = nn.ModuleList(
            [nn.Conv2d(embed_dim, features, kernel_size=1) for _ in self.hook_layers]
        )
        # DPT Reassemble: shallow -> fine (4x, 2x), deep -> coarse (1x, 0.5x)
        self.reassemble = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(features, features, kernel_size=2, stride=2, bias=False),
                    _make_group_norm(features),
                    nn.GELU(),
                    nn.ConvTranspose2d(features, features, kernel_size=2, stride=2),
                ),
                nn.ConvTranspose2d(features, features, kernel_size=2, stride=2),
                nn.Conv2d(features, features, kernel_size=3, padding=1),
                nn.Conv2d(features, features, kernel_size=3, stride=2, padding=1),
            ]
        )
        self.fusions = nn.ModuleList(
            [_ResidualConvBlockGN(features) for _ in self.hook_layers]
        )

        # Lightweight 2-stage RGB edge stem at H and H/2 resolution
        self.rgb_stem_full = nn.Sequential(
            nn.Conv2d(3, low_ch, kernel_size=3, padding=1, bias=False),
            _make_group_norm(low_ch),
            nn.GELU(),
            nn.Conv2d(low_ch, low_ch, kernel_size=3, padding=1, bias=False),
            _make_group_norm(low_ch),
            nn.GELU(),
        )
        self.rgb_stem_half = nn.Sequential(
            nn.Conv2d(low_ch, mid_ch, kernel_size=3, stride=2, padding=1, bias=False),
            _make_group_norm(mid_ch),
            nn.GELU(),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            _make_group_norm(mid_ch),
            nn.GELU(),
        )

        # Progressive conv-upsampling: ph*4 -> ph*8 -> H/2 -> H
        self.up_x8 = nn.Sequential(
            nn.ConvTranspose2d(features, mid_ch, kernel_size=2, stride=2, bias=False),
            _make_group_norm(mid_ch),
            nn.GELU(),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            _make_group_norm(mid_ch),
            nn.GELU(),
        )
        self.fuse_half = nn.Sequential(
            nn.Conv2d(mid_ch * 2, low_ch, kernel_size=3, padding=1, bias=False),
            _make_group_norm(low_ch),
            nn.GELU(),
            _ResidualConvBlockGN(low_ch),
        )
        self.fuse_full = nn.Sequential(
            nn.Conv2d(low_ch * 2, low_ch, kernel_size=3, padding=1, bias=False),
            _make_group_norm(low_ch),
            nn.GELU(),
            _ResidualConvBlockGN(low_ch),
        )
        self.out_conv = nn.Conv2d(low_ch, 1, kernel_size=1)

        # Center initial log-depth bias near indoor midpoint (~2.2m) rather than 5.05m
        init_d = min(max(2.2, self.min_depth * 1.1), self.max_depth * 0.9)
        p = math.log(init_d / self.min_depth) / self.log_depth_ratio
        p = min(max(p, 1e-4), 1.0 - 1e-4)
        nn.init.constant_(self.out_conv.bias, math.log(p / (1.0 - p)))

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor],
        patch_grid: Sequence[int],
        out_size: Sequence[int],
        pixel_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pixel_values is None:
            raise ValueError("DPTDepthHeadV2 requires pixel_values for the RGB edge stem.")

        ph, pw = patch_grid
        out_h, out_w = int(out_size[0]), int(out_size[1])
        n_patches = ph * pw
        device_type = "cuda" if pixel_values.is_cuda else "cpu"

        # Execute dense head in pure fp32 to eliminate bf16 ULP quantization on flat surfaces
        with torch.amp.autocast(device_type, enabled=False):
            feats: List[torch.Tensor] = []
            for layer_idx, proj, reassemble in zip(
                self.hook_layers, self.projects, self.reassemble
            ):
                hs = hidden_states[min(layer_idx + 1, len(hidden_states) - 1)].float()
                spatial = hs[:, -n_patches:, :]
                b, _, c = spatial.shape
                feat = spatial.transpose(1, 2).reshape(b, c, ph, pw)
                feats.append(reassemble(proj(feat)))

            # Top-down residual fusion: 0.5x -> 1x -> 2x -> 4x of patch grid
            fused = self.fusions[3](feats[3])
            for idx in (2, 1, 0):
                fused = F.interpolate(
                    fused, size=feats[idx].shape[-2:], mode="bilinear", align_corners=False
                )
                fused = self.fusions[idx](fused + feats[idx])

            logits = self._decode_logits(fused, pixel_values, out_h, out_w)
            return self.min_depth * torch.exp(self.log_depth_ratio * torch.sigmoid(logits))

    def _decode_logits(
        self,
        fused: torch.Tensor,
        pixel_values: torch.Tensor,
        out_h: int,
        out_w: int,
    ) -> torch.Tensor:
        """Progressive RGB-guided conv upsampling from fused DPT grid to full-res log-depth logits."""
        px_f = pixel_values.float()
        rgb_full = self.rgb_stem_full(px_f)
        rgb_half = self.rgb_stem_half(rgb_full)

        # Progressive upsampling: ph*4 -> ph*8 -> H/2 -> H
        x = self.up_x8(fused)
        x = F.interpolate(x, size=rgb_half.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse_half(torch.cat([x, rgb_half], dim=1))
        x = F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False)
        x = self.fuse_full(torch.cat([x, rgb_full], dim=1))
        return self.out_conv(x)


class DPTDepthHeadV3(DPTDepthHeadV2):
    """DPTDepthHeadV2 + multi-scale ViT [CLS] readout injection and global metric log-scale calibrator."""

    def __init__(
        self,
        embed_dim: int,
        features: int = 128,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
        hook_layers: Sequence[int] = (2, 5, 8, 11),
    ) -> None:
        super().__init__(
            embed_dim=embed_dim,
            features=features,
            min_depth=min_depth,
            max_depth=max_depth,
            hook_layers=hook_layers,
        )
        self.log_min_depth = math.log(self.min_depth)
        self.log_max_depth = math.log(self.max_depth)
        self.cls_projs = nn.ModuleList(
            [nn.Linear(embed_dim, features) for _ in self.hook_layers]
        )
        self.scale_head = nn.Sequential(
            nn.LayerNorm(embed_dim + features),
            nn.Linear(embed_dim + features, features),
            nn.GELU(),
            nn.Linear(features, 1),
        )
        # Zero-init global metric log-scale offset so step 0 starts calibrated near midpoint
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.zeros_(self.scale_head[-1].bias)

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor],
        patch_grid: Sequence[int],
        out_size: Sequence[int],
        pixel_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pixel_values is None:
            raise ValueError("DPTDepthHeadV3 requires pixel_values for the RGB edge stem.")

        ph, pw = patch_grid
        out_h, out_w = int(out_size[0]), int(out_size[1])
        n_patches = ph * pw
        device_type = "cuda" if pixel_values.is_cuda else "cpu"

        with torch.amp.autocast(device_type, enabled=False):
            feats: List[torch.Tensor] = []
            for layer_idx, proj, cls_proj, reassemble in zip(
                self.hook_layers, self.projects, self.cls_projs, self.reassemble
            ):
                hs = hidden_states[min(layer_idx + 1, len(hidden_states) - 1)].float()
                cls_tok = hs[:, 0, :]
                spatial = hs[:, -n_patches:, :]
                b, _, c = spatial.shape
                feat = spatial.transpose(1, 2).reshape(b, c, ph, pw)
                reassembled = reassemble(proj(feat))
                feats.append(reassembled + cls_proj(cls_tok).view(b, -1, 1, 1))

            fused = self.fusions[3](feats[3])
            for idx in (2, 1, 0):
                fused = F.interpolate(
                    fused, size=feats[idx].shape[-2:], mode="bilinear", align_corners=False
                )
                fused = self.fusions[idx](fused + feats[idx])

            logits = self._decode_logits(fused, pixel_values, out_h, out_w)
            last_cls = hidden_states[-1][:, 0, :].float()
            fused_pool = F.adaptive_avg_pool2d(fused, 1).flatten(1)
            delta_log_scale = 0.7 * torch.tanh(
                self.scale_head(torch.cat([last_cls, fused_pool], dim=1))
            ).view(fused.shape[0], 1, 1, 1)

            log_depth = (
                self.log_min_depth
                + self.log_depth_ratio * torch.sigmoid(logits)
                + delta_log_scale
            ).clamp(self.log_min_depth, self.log_max_depth)
            return torch.exp(log_depth)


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

    def forward(self, hidden_states: Sequence[torch.Tensor], *_: Any, **__: Any) -> torch.Tensor:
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
            head_type = str(head_cfg.get("type", "dpt_v1")).lower()
            head_cls = {
                "dpt_v1": DPTDepthHead,
                "dpt_v2": DPTDepthHeadV2,
                "dpt_v3": DPTDepthHeadV3,
            }.get(head_type)
            if head_cls is None:
                raise ValueError(f"Unsupported model.head.type={head_type!r}")
            self.head = head_cls(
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
        if self.task == "depth":
            return self.head(outputs.hidden_states, patch_grid, (h, w), pixel_values=pixel_values)
        return self.head(outputs.hidden_states, patch_grid, (h, w))

    def parameter_summary(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pct = 100.0 * trainable / max(total, 1)
        return f"Trainable params: {trainable:,} / {total:,} ({pct:.2f}%)"


class _DepthAnythingV2Decoder(nn.Module):
    """Wraps pretrained Depth Anything V2 neck + metric head in fp32 for sharp, quantization-free depth."""

    def __init__(
        self,
        neck: nn.Module,
        dav2_head: nn.Module,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
        use_log_scale: bool = False,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.neck = neck
        self.dav2_head = dav2_head
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.use_log_scale = bool(use_log_scale)
        if self.use_log_scale:
            self.log_scale = nn.Parameter(
                torch.tensor(math.log(max(float(init_scale), 1e-3)), dtype=torch.float32)
            )

    def forward(
        self,
        feature_maps: Sequence[torch.Tensor],
        patch_h: int,
        patch_w: int,
        out_size: Sequence[int],
    ) -> torch.Tensor:
        device_type = "cuda" if feature_maps[0].is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            fmaps_f = [f.float() for f in feature_maps]
            fused = self.neck(fmaps_f, patch_h, patch_w)
            pred = self.dav2_head(fused, patch_h, patch_w)
            if pred.ndim == 3:
                pred = pred.unsqueeze(1)
            if self.use_log_scale:
                pred = pred * torch.exp(self.log_scale.clamp(-2.0, 2.0))
            if tuple(pred.shape[-2:]) != (int(out_size[0]), int(out_size[1])):
                pred = F.interpolate(
                    pred,
                    size=(int(out_size[0]), int(out_size[1])),
                    mode="bilinear",
                    align_corners=False,
                )
            return pred.clamp(self.min_depth, self.max_depth)


class DepthAnythingV2LoRAModel(nn.Module):
    """Depth Anything V2 ViT-Base (pretrained backbone + DPT neck/head) with LoRA adaptation."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        m_cfg = cfg["model"]
        self.task = cfg.get("task", "depth")
        self.mode = m_cfg.get("mode", "lora")

        base = AutoModelForDepthEstimation.from_pretrained(m_cfg["backbone"])
        self.patch_size = int(getattr(base.config, "patch_size", 14))
        backbone = base.backbone

        if m_cfg.get("gradient_checkpointing", True) and hasattr(
            backbone, "gradient_checkpointing_enable"
        ):
            backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(backbone, "enable_input_require_grads"):
                backbone.enable_input_require_grads()

        if self.mode == "lora":
            lora_cfg = m_cfg["lora"]
            targets = _resolve_lora_targets(backbone, lora_cfg["target_modules"])
            peft_config = LoraConfig(
                r=int(lora_cfg["r"]),
                lora_alpha=int(lora_cfg["lora_alpha"]),
                lora_dropout=float(lora_cfg.get("lora_dropout", 0.15)),
                target_modules=targets,
                bias="none",
            )
            self.backbone = get_peft_model(backbone, peft_config)
        elif self.mode == "linear_probe":
            for p in backbone.parameters():
                p.requires_grad = False
            self.backbone = backbone
        elif self.mode == "full":
            for p in backbone.parameters():
                p.requires_grad = True
            self.backbone = backbone
        else:
            raise ValueError(f"Unsupported model.mode={self.mode!r}")

        head_cfg = m_cfg.get("head", {})
        self.head = _DepthAnythingV2Decoder(
            neck=base.neck,
            dav2_head=base.head,
            min_depth=float(head_cfg.get("min_depth", 0.1)),
            max_depth=float(head_cfg.get("max_depth", 10.0)),
            use_log_scale=bool(head_cfg.get("use_log_scale", False)),
            init_scale=float(head_cfg.get("init_scale", 1.0)),
        )
        if bool(head_cfg.get("freeze_neck", False)):
            for p in self.head.neck.parameters():
                p.requires_grad = False
        if bool(head_cfg.get("freeze_dav2_head", False)):
            for p in self.head.dav2_head.parameters():
                p.requires_grad = False

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        _, _, h, w = pixel_values.shape
        outputs = self.backbone(pixel_values=pixel_values)
        patch_h = h // self.patch_size
        patch_w = w // self.patch_size
        return self.head(outputs.feature_maps, patch_h, patch_w, (h, w))

    def parameter_summary(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pct = 100.0 * trainable / max(total, 1)
        return f"Trainable params: {trainable:,} / {total:,} ({pct:.2f}%)"


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    arch = str(cfg["model"].get("arch", "vit_dpt")).lower()
    if arch == "depth_anything_v2":
        return DepthAnythingV2LoRAModel(cfg)
    return ViTFineTuneModel(cfg)
