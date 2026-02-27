import os
from pathlib import Path
import sys
import json
import gzip
import argparse
import numpy as np
from PIL import Image
from typing import Dict, Optional

import torch
import torch.nn as nn
import torchvision
from einops import rearrange

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from misc.image_io import save_image, save_interpolated_video
from src.utils.image import process_image
from src.misc.utils import vis_depth_map


from src.model.model.anysplat import AnySplat
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.model.ply_export import export_ply

def setup_args():
    """Set up command-line arguments for the eval NVS script."""
    parser = argparse.ArgumentParser(description='Test AnySplat on NVS evaluation')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to NVS dataset')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to partial checkpoint (trainable-only) — lightning .ckpt or .pth')
    parser.add_argument('--backbone_checkpoint', type=str, default=None,
                        help='Path to backbone checkpoint (full model) — used to fill remaining weights')
    parser.add_argument('--llffhold', type=int, default=8, help='LLFF holdout')
    parser.add_argument('--ctx_indices', type=str, default=None, help='Context indices (comma-separated, e.g., "0,1,2,3")')
    parser.add_argument('--tgt_indices', type=str, default=None, help='Target indices (comma-separated, e.g., "4,5,6,7")')
    parser.add_argument('--output_path', type=str, default="outputs/nvs", help='Path to output directory')
    return parser.parse_args()

def _extract_state_dict(ckpt: dict) -> Dict[str, torch.Tensor]:
    """
    Given a loaded checkpoint (torch.load output), return the inner state_dict-like mapping.
    Accepts:
      - a Lightning .ckpt where ckpt['state_dict'] is present
      - a dict of tensors (state_dict)
      - a dict with nested 'model' or other prefixes
    """
    if not isinstance(ckpt, dict):
        return {}
    # Common Lightning pattern
    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        return ckpt["state_dict"]
    # Some checkpoints have top-level 'model' dict
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt["model"]
    # Otherwise assume it's already a state-dict-like mapping
    # Filter values to tensor / numpy / torch-compatible
    return {k: v for k, v in ckpt.items() if isinstance(v, (torch.Tensor,))}

def _find_matching_key(model_key: str, sd_keys_set: set) -> Optional[str]:
    """
    Try to find a key in sd_keys_set that corresponds to model_key by testing:
    - exact match
    - adding/removing a leading "model." prefix
    - tail-match (last token)
    Returns the matching key from sd_keys_set or None.
    """
    if model_key in sd_keys_set:
        return model_key
    if model_key.startswith("model.") and model_key[len("model."):] in sd_keys_set:
        return model_key[len("model."):]
    if ("model." + model_key) in sd_keys_set:
        return "model." + model_key
    # tail match - best effort
    tail = model_key.split(".")[-1]
    # prefer exact tail match among candidates that also contain some context
    candidates = [k for k in sd_keys_set if k.split(".")[-1] == tail]
    if len(candidates) == 1:
        return candidates[0]
    # if multiple candidates, try to find one where the last two tokens match
    if len(candidates) > 1:
        model_tail2 = ".".join(model_key.split(".")[-2:])
        for k in candidates:
            if model_tail2 == ".".join(k.split(".")[-2:]):
                return k
    return None

def merge_backbone_and_partial(
    model: torch.nn.Module,
    backbone_ckpt_path: Optional[str],
    partial_ckpt_path: Optional[str],
    device: torch.device = torch.device("cpu"),
) -> None:
    """
    Load backbone checkpoint (full) then partial checkpoint (trainable-only) and merge them.
    The partial checkpoint overrides matching keys from the backbone.
    After merging, load into `model` with strict=False.
    """
    model_sd = model.state_dict()
    merged: Dict[str, torch.Tensor] = {}

    # 1) Load backbone state dict (if provided)
    backbone_sd = {}
    if backbone_ckpt_path is not None:
        print(f"Loading backbone checkpoint: {backbone_ckpt_path}")
        ck = torch.load(backbone_ckpt_path, map_location=device)
        backbone_sd = _extract_state_dict(ck)
        bs_keys = set(backbone_sd.keys())
        # Fill merged from backbone for keys that match
        for mkey in model_sd.keys():
            match = _find_matching_key(mkey, bs_keys)
            if match is not None:
                # Check shape compatibility before loading
                checkpoint_shape = backbone_sd[match].shape
                model_shape = model_sd[mkey].shape
                if checkpoint_shape == model_shape:
                    merged[mkey] = backbone_sd[match].to(device)
                else:
                    print(f"  Skipping {mkey}: shape mismatch (checkpoint: {checkpoint_shape}, model: {model_shape})")
        print(f"Backbone provided values for {len(merged)} / {len(model_sd)} model keys (after matching).")
    else:
        print("No backbone checkpoint provided; will try HuggingFace pretrained or random init for missing keys.")

    # 2) Load partial (trainable-only) checkpoint and override merged entries
    partial_sd = {}
    if partial_ckpt_path is not None:
        print(f"Loading partial checkpoint: {partial_ckpt_path}")
        ckp = torch.load(partial_ckpt_path, map_location=device)
        partial_sd = _extract_state_dict(ckp)
        ps_keys = set(partial_sd.keys())
        overridden = 0
        for mkey in model_sd.keys():
            match = _find_matching_key(mkey, ps_keys)
            if match is not None:
                # Check shape compatibility before loading
                checkpoint_shape = partial_sd[match].shape
                model_shape = model_sd[mkey].shape
                if checkpoint_shape == model_shape:
                    merged[mkey] = partial_sd[match].to(device)
                    overridden += 1
                else:
                    print(f"  Skipping {mkey}: shape mismatch (checkpoint: {checkpoint_shape}, model: {model_shape})")
        print(f"Partial checkpoint provided/overrode {overridden} keys.")
    else:
        print("No partial checkpoint provided.")

    # 3) If some keys are still missing, leave them out — load_state_dict(..., strict=False) will keep defaults
    missing_keys = [k for k in model_sd.keys() if k not in merged]
    if missing_keys:
        print(f"{len(missing_keys)} keys remain missing and will use model initialization (or HF pretrained later).")
    else:
        print("Merged state dict covers all model keys.")

    # 4) Load merged into model (strict=False). This allows partial loading.
    incompatible = model.load_state_dict(merged, strict=False)
    if incompatible.missing_keys:
        print(f"Missing keys: {len(incompatible.missing_keys)}")
    if incompatible.unexpected_keys:
        print(f"Unexpected keys: {len(incompatible.unexpected_keys)}")

def compute_metrics(pred_image, image):
    psnr = compute_psnr(pred_image, image)
    ssim = compute_ssim(pred_image, image)
    lpips = compute_lpips(pred_image, image)
    return psnr, ssim, lpips

def evaluate(args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Use new loading logic
    if args.backbone_checkpoint is None and args.checkpoint is None:
        print("No checkpoints provided; loading pretrained AnySplat from HuggingFace.")
        model = AnySplat.from_pretrained("lhjiang/anysplat")
        model.to(device)
    else:
        # If you have a checkpoint, you need to create the model with the same config it was trained with
        # Option 1: Load from your checkpoint's config (if saved)
        # Option 2: Create model with your training config
        
        # Try to load the checkpoint to inspect its config
        ckpt_path = args.backbone_checkpoint or args.checkpoint
        print(f"Loading checkpoint to determine model config: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location='cpu')
        
        # Check if config is saved in checkpoint
        if 'hyper_parameters' in ckpt:
            print("Found hyperparameters in checkpoint, but model creation from config not implemented.")
            print("Using HuggingFace pretrained model instead. Some weights may not load correctly.")
        
        # Create model from HF pretrained (this may have different architecture)
        print("Creating model from HuggingFace base.")
        model = AnySplat.from_pretrained("lhjiang/anysplat")
        model.to(device)

        # Merge backbone -> partial (partial overrides)
        # This will skip mismatched shapes
        merge_backbone_and_partial(
            model,
            backbone_ckpt_path=args.backbone_checkpoint,
            partial_ckpt_path=args.checkpoint,
            device=device,
        )
    
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    
    os.makedirs(args.output_path, exist_ok=True)

    # load images
    image_folder = args.data_dir
    image_names = sorted([os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    images = [process_image(img_path) for img_path in image_names]
    
    # Get indices from arguments or use llffhold
    if args.ctx_indices is not None and args.tgt_indices is not None:
        ctx_indices = [int(idx) for idx in args.ctx_indices.split(',')]
        tgt_indices = [int(idx) for idx in args.tgt_indices.split(',')]
        print(f"Using provided context indices: {ctx_indices}")
        print(f"Using provided target indices: {tgt_indices}")
    else:
        ctx_indices = [idx for idx, name in enumerate(image_names) if idx % args.llffhold != 0]
        tgt_indices = [idx for idx, name in enumerate(image_names) if idx % args.llffhold == 0]
        print(f"Using llffhold={args.llffhold} for indices")
        print(f"Context indices: {ctx_indices}")
        print(f"Target indices: {tgt_indices}")
    
    ctx_images = torch.stack([images[i] for i in ctx_indices], dim=0).unsqueeze(0).to(device)
    tgt_images = torch.stack([images[i] for i in tgt_indices], dim=0).unsqueeze(0).to(device)

    ctx_images = (ctx_images+1)*0.5
    tgt_images = (tgt_images+1)*0.5
    b, v, _, h, w = tgt_images.shape

    # run inference
    # Pass pretrained_features=None explicitly to avoid the error
    encoder_output = model.encoder(
        ctx_images,
        global_step=0,
        visualization_dump={},
        pretrained_features=None,  # Add this to use encoder's own feature extraction
    )
    gaussians, pred_context_pose = encoder_output.gaussians, encoder_output.pred_context_pose
    # save gaussians in .pt format
    # torch.save(gaussians, Path(f"{args.output_path}/gaussians.pt"))
    torch.save(pred_context_pose, Path(f"{args.output_path}/pred_context_pose.pt"))
    # export gaussians in .ply format for visualization
    export_ply(gaussians.means[0], gaussians.scales[0], gaussians.rotations[0], gaussians.harmonics[0], gaussians.opacities[0], Path(f"{args.output_path}/gaussians.ply"))
    
    num_context_view = ctx_images.shape[1]
    vggt_input_image = torch.cat((ctx_images, tgt_images), dim=1).to(torch.bfloat16)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False, dtype=torch.bfloat16):
        aggregated_tokens_list, patch_start_idx = model.encoder.aggregator(vggt_input_image, intermediate_layer_idx=model.encoder.cfg.intermediate_layer_idx)
    with torch.cuda.amp.autocast(enabled=False):
        fp32_tokens = [token.float() for token in aggregated_tokens_list]
        pred_all_pose_enc = model.encoder.camera_head(fp32_tokens)[-1]
        pred_all_extrinsic, pred_all_intrinsic = pose_encoding_to_extri_intri(pred_all_pose_enc, vggt_input_image.shape[-2:])

    extrinsic_padding = torch.tensor([0, 0, 0, 1], device=pred_all_extrinsic.device, dtype=pred_all_extrinsic.dtype).view(1, 1, 1, 4).repeat(b, vggt_input_image.shape[1], 1, 1)
    pred_all_extrinsic = torch.cat([pred_all_extrinsic, extrinsic_padding], dim=2).inverse()

    pred_all_intrinsic[:, :, 0] = pred_all_intrinsic[:, :, 0] / w
    pred_all_intrinsic[:, :, 1] = pred_all_intrinsic[:, :, 1] / h
    pred_all_context_extrinsic, pred_all_target_extrinsic = pred_all_extrinsic[:, :num_context_view], pred_all_extrinsic[:, num_context_view:]
    pred_all_context_intrinsic, pred_all_target_intrinsic = pred_all_intrinsic[:, :num_context_view], pred_all_intrinsic[:, num_context_view:]

    scale_factor = pred_context_pose['extrinsic'][:, :, :3, 3].mean() / pred_all_context_extrinsic[:, :, :3, 3].mean()
    pred_all_target_extrinsic[..., :3, 3] = pred_all_target_extrinsic[..., :3, 3] * scale_factor
    pred_all_context_extrinsic[..., :3, 3] = pred_all_context_extrinsic[..., :3, 3] * scale_factor
    print("scale_factor:", scale_factor)
    
    output = model.decoder.forward(
        gaussians,
        pred_all_target_extrinsic,
        pred_all_target_intrinsic.float(),
        torch.ones(1, v, device=device) * 0.01,
        torch.ones(1, v, device=device) * 100,
        (h, w)
        )

    save_interpolated_video(pred_all_context_extrinsic, pred_all_context_intrinsic, b, h, w, gaussians, args.output_path, model.decoder)
    
    # Save original images
    save_path = Path(args.output_path)
    for idx, (gt_image, pred_image) in enumerate(zip(tgt_images[0], output.color[0])):
        save_image(gt_image, save_path / "gt" / f"{idx:0>6}.jpg")
        save_image(pred_image, save_path / "pred" / f"{idx:0>6}.jpg")

    # save depth maps
    for idx, depth_map in enumerate(output.depth[0]):
        vis_depth = vis_depth_map(depth_map.unsqueeze(0))[0]  # vis_depth_map expects (v, h, w), returns (v, 3, h, w)
        save_image(vis_depth, save_path / "depth" / f"{idx:0>6}.jpg")
    
    # compute metrics
    psnr, ssim, lpips = compute_metrics(output.color[0], tgt_images[0])
    print(f"PSNR: {psnr.mean():.2f}, SSIM: {ssim.mean():.3f}, LPIPS: {lpips.mean():.3f}")
    
    #save metrics
    with open(save_path / "metrics.txt", "w") as f:
        f.write(f"PSNR: {psnr.mean():.2f}\n")
        f.write(f"SSIM: {ssim.mean():.3f}\n")
        f.write(f"LPIPS: {lpips.mean():.3f}\n")

if __name__ == "__main__":
    args = setup_args()
    evaluate(args)
