from dataclasses import dataclass, field
from typing import Literal, Optional

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor, nn

from src.dataset.types import BatchedViews
from .backbone import Backbone
from .backbone_resnet import BackboneResnet, BackboneResnetCfg


@dataclass
class BackboneDinoCfg:
    name: Literal["dino"]
    model: str = "dino_vits16"  # Model name: old DINO or "facebook/dinov2-base" for DINOv2
    d_out: int = 768
    use_dinov2: bool = False  # Set to True to use DINOv2 from HuggingFace
    use_registers: bool = False  # For DINOv2 with registers
    frozen: bool = False  # Freeze backbone weights
    use_features: bool = True  # Use features directly
    patch_size: int = 14  # Patch size for DINOv2
    intermediate_layer_idx: list = field(default_factory=lambda: [3, 6, 9, 11])  # Which layers to extract


class BackboneDino(Backbone[BackboneDinoCfg]):
    def __init__(self, cfg: BackboneDinoCfg, d_in: int) -> None:
        super().__init__(cfg)
        assert d_in == 3
        
        self.use_dinov2 = cfg.use_dinov2
        
        if self.use_dinov2:
            # Use DINOv2 from HuggingFace (requires transformers)
            try:
                from transformers import AutoModel, AutoImageProcessor
                self.model = AutoModel.from_pretrained(cfg.model)
                self.processor = AutoImageProcessor.from_pretrained(cfg.model)
                self.hidden_dim = self.model.config.hidden_size
                self._patch_size = self.model.config.patch_size
                
                # Projection layer if needed
                if cfg.d_out != self.hidden_dim:
                    self.projection = nn.Linear(self.hidden_dim, cfg.d_out)
                else:
                    self.projection = nn.Identity()
                
                # Freeze if needed
                if cfg.frozen:
                    for param in self.model.parameters():
                        param.requires_grad = False
                        
                print(f"Loaded DINOv2 from HuggingFace: {cfg.model} (hidden_dim={self.hidden_dim})")
            except ImportError:
                raise ImportError(
                    "transformers library is required for DINOv2. "
                    "Install with: pip install transformers"
                )
        else:
            # Use old DINO from torch.hub
            self.dino = torch.hub.load("facebookresearch/dino:main", cfg.model)
            self.resnet_backbone = BackboneResnet(
                BackboneResnetCfg("resnet", "dino_resnet50", 4, False, cfg.d_out),
                d_in,
            )
            self.global_token_mlp = nn.Sequential(
                nn.Linear(768, 768),
                nn.ReLU(),
                nn.Linear(768, cfg.d_out),
            )
            self.local_token_mlp = nn.Sequential(
                nn.Linear(768, 768),
                nn.ReLU(),
                nn.Linear(768, cfg.d_out),
            )
            self._patch_size = 16 if "16" in cfg.model else 8
            print(f"Loaded old DINO from torch.hub: {cfg.model}")
        
        self._d_out = cfg.d_out

    def forward(
        self,
        context: BatchedViews,
    ) -> Float[Tensor, "batch view d_out height width"]:
        if self.use_dinov2:
            return self._forward_dinov2(context)
        else:
            return self._forward_old_dino(context)

    def _forward_dinov2(
        self,
        context: BatchedViews,
    ) -> Float[Tensor, "batch view d_out height width"]:
        """Forward pass for DINOv2"""
        images = context["image"]
        b, v, c, h, w = images.shape
        
        # Ensure dimensions are compatible with patch size
        assert h % self._patch_size == 0 and w % self._patch_size == 0, \
            f"Image dimensions ({h}, {w}) must be divisible by patch size ({self._patch_size})"
        
        # Reshape to (B*V, C, H, W)
        images = rearrange(images, "b v c h w -> (b v) c h w")
        
        # Forward through DINOv2
        outputs = self.model(
            pixel_values=images,
            output_hidden_states=True,
            return_dict=True,
        )
        
        # Extract patch tokens (remove CLS token)
        hidden_states = outputs.hidden_states[-1]
        patch_tokens = hidden_states[:, 1:, :]  # Remove CLS token
        
        # Project if needed
        patch_tokens = self.projection(patch_tokens)
        
        # Reshape to spatial layout
        num_patches_h = h // self._patch_size
        num_patches_w = w // self._patch_size
        
        features = rearrange(
            patch_tokens,
            "(b v) (h w) d -> b v d (h ph) (w pw)",
            b=b,
            v=v,
            h=num_patches_h,
            w=num_patches_w,
            ph=self._patch_size,
            pw=self._patch_size,
        )
        
        return features

    def _forward_old_dino(
        self,
        context: BatchedViews,
    ) -> Float[Tensor, "batch view d_out height width"]:
        """Forward pass for old DINO"""
        b, v, _, h, w = context["image"].shape
        
        # Compute features from the DINO-pretrained resnet50.
        resnet_features = self.resnet_backbone(context)
        
        # Compute global features from DINO ViT.
        images = rearrange(context["image"], "b v c h w -> (b v) c h w")
        global_token = self.dino(images)
        global_token = self.global_token_mlp(global_token)
        global_token = rearrange(global_token, "(b v) c -> b v c 1 1", b=b, v=v)
        global_token = repeat(global_token, "b v c 1 1 -> b v c h w", h=h, w=w)
        
        # Combine
        features = resnet_features + global_token
        
        return features

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def d_out(self) -> int:
        return self._d_out
