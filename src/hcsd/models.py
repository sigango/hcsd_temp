"""Detectors: a fine-tuned ResNet-50 and linear probes on frozen CLIP / DINOv2 / ResNet features."""

import timm
import torch
from torch import nn

# name -> (constructor kind, model id, normalization, feature dim)
BACKBONES = {
    "clip_vitl14": ("open_clip", ("ViT-L-14", "openai"), "clip", 768),
    "clip_vitb32": ("open_clip", ("ViT-B-32", "openai"), "clip", 512),
    "dinov2_vitl14": ("timm", "vit_large_patch14_dinov2.lvd142m", "imagenet", 1024),
    "dinov2_vits14": ("timm", "vit_small_patch14_dinov2.lvd142m", "imagenet", 384),
}


def build_classifier(arch: str = "resnet50", pretrained: bool = True) -> nn.Module:
    """Single-logit classifier; logit > 0 means fake."""
    return timm.create_model(arch, pretrained=pretrained, num_classes=1)


class FrozenBackbone(nn.Module):
    """Wraps a pretrained encoder so that forward(x) returns pooled features."""

    def __init__(self, name: str, pretrained: bool = True, checkpoint: str | None = None, arch: str = "resnet50"):
        super().__init__()
        if name == "resnet_ckpt":
            model = build_classifier(arch, pretrained=False)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            self.encoder, self.kind, self.norm = model, "timm_ckpt", "imagenet"
            self.dim = model.num_features
        else:
            kind, model_id, self.norm, self.dim = BACKBONES[name]
            self.kind = kind
            if kind == "open_clip":
                import open_clip

                arch_name, tag = model_id
                model = open_clip.create_model(arch_name, pretrained=tag if pretrained else None)
                self.encoder = model.visual
            else:
                self.encoder = timm.create_model(model_id, pretrained=pretrained, num_classes=0, img_size=224)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        if self.kind == "timm_ckpt":
            return self.encoder.forward_head(self.encoder.forward_features(x), pre_logits=True)
        return self.encoder(x)


class LinearProbe(nn.Module):
    """Standardization followed by one linear unit, as in UnivFD."""

    def __init__(self, dim: int, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())
        self.fc = nn.Linear(dim, 1)

    def forward(self, f):
        return self.fc((f.float() - self.mean) / self.std).squeeze(-1)
