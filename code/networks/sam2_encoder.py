import os
import sys
from typing import Sequence, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SAM2Encoder(nn.Module):
    def __init__(
        self,
        out_dims: Sequence[int] = (96, 192, 384, 768),
        patch_size: int = 4,
        cfg_name: str = "sam2_hiera_l.yaml",
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        freeze: bool = True,
    ):
        super().__init__()
        self.out_dims = tuple(out_dims)
        self.patch_size = int(patch_size)

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from sam2.build_sam import build_sam2

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        model = build_sam2(cfg_name, checkpoint_path, device=device, mode="eval")
        for attr in [
            "sam_mask_decoder",
            "sam_prompt_encoder",
            "memory_encoder",
            "memory_attention",
            "mask_downsample",
            "obj_ptr_tpos_proj",
            "obj_ptr_proj",
        ]:
            if hasattr(model, attr):
                delattr(model, attr)
        if hasattr(model, "image_encoder") and hasattr(model.image_encoder, "neck"):
            delattr(model.image_encoder, "neck")

        self.encoder = model.image_encoder.trunk
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.proj = nn.ModuleList([nn.LazyConv2d(dim, kernel_size=1, bias=False) for dim in self.out_dims])

    def _expected_hw(self, input_hw: Tuple[int, int], stage: int) -> Tuple[int, int]:
        h, w = input_hw
        scale = self.patch_size * (2**stage)
        return max(1, h // scale), max(1, w // scale)

    def forward(self, x: torch.Tensor):
        feats = self.encoder(x)
        if not isinstance(feats, (list, tuple)) or len(feats) != 4:
            raise RuntimeError(f"SAM2 trunk should return 4 feature maps, got: {type(feats)}")

        out = []
        input_hw = (x.shape[-2], x.shape[-1])
        for i, feat in enumerate(feats):
            feat = self.proj[i](feat)
            exp_h, exp_w = self._expected_hw(input_hw, i)
            if feat.shape[-2] != exp_h or feat.shape[-1] != exp_w:
                feat = F.interpolate(feat, size=(exp_h, exp_w), mode="bilinear", align_corners=False)
            out.append(feat.permute(0, 2, 3, 1).contiguous())
        return tuple(out)
