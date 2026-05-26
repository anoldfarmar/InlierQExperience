#!/usr/bin/env python3
"""
Phase A: InlierQ-based Unsupervised Spatial Purification of Calibration Dataset.

Implements the InlierQ algorithm to separate inlier (task-relevant) regions
from anomaly (background noise) regions in calibration images, then paints
anomaly regions with fixed gray (114) to produce a purified calibration set.

Algorithm:
  1. Forward FP32 YOLO model on each calibration image
  2. Hook intermediate feature layers and class logit outputs
  3. Compute gradient-aware volumetric saliency scores via BCE auxiliary loss
  4. Fit 2-component GMM via EM to classify inlier vs anomaly per spatial volume
  5. Upsample anomaly masks to image resolution and paint background gray (114)
"""

import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def setup_model(model_path: str):
    """Load YOLO model and prepare for InlierQ gradient computation."""
    from ultralytics import YOLO

    model = YOLO(model_path)
    m = model.model
    m.eval()  # eval mode for correct BN stats, but grad still flows via input

    return model, m


def register_hooks(m, detect):
    """Register forward hooks on feature maps and class logit layers."""
    feat_maps = {}
    class_logits = {}
    handles = []

    def feat_hook(idx):
        def fn(module, input, output):
            output.retain_grad()
            feat_maps[f"scale_{idx}"] = output

        return fn

    def class_hook(idx):
        def fn(module, input, output):
            class_logits[f"scale_{idx}"] = output

        return fn

    # Feature layers: 16 (P3/8), 19 (P4/16), 22 (P5/32)
    for i, layer_idx in enumerate([16, 19, 22]):
        h = m.model[layer_idx].register_forward_hook(feat_hook(i))
        handles.append(h)

    # Class logit Conv2d (last layer in each cv3 branch)
    for i in range(3):
        h = detect.cv3[i][-1].register_forward_hook(class_hook(i))
        handles.append(h)

    return feat_maps, class_logits, handles


def preprocess_image(img_path: str, img_size: int = 640):
    """Load and preprocess image for YOLO model input."""
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    # Normalize: [0,255] -> [0,1]
    img_tensor = torch.from_numpy(img_resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return img_tensor, img_resized


def compute_saliency(img_tensor, m, feat_maps, class_logits, top_k_ratio: float = 0.05):
    """
    Forward pass + backward to compute gradient-aware saliency scores.

    Returns dict of {scale_name: saliency_map [1, H, W]}.
    """
    img_tensor = img_tensor.clone().requires_grad_(True)

    # Forward pass
    preds = m(img_tensor)

    # Get class logits from hooks
    logits_list = [class_logits[f"scale_{i}"] for i in range(3)]

    # Concatenate all spatial locations
    all_logits = torch.cat([l.reshape(l.shape[0], -1) for l in logits_list], dim=1).squeeze(0)

    # Top-K confident positions → maximize their logits directly.
    # This ensures gradient is non-zero ONLY at object regions (top-K),
    # giving HIGH saliency to objects and ZERO saliency to background.
    K = max(1, int(len(all_logits) * top_k_ratio))
    topk_vals, topk_idx = torch.topk(all_logits, K)

    # Loss: maximize mean logit at top-K positions
    # ∂L/∂logit = -1/K at top-K, 0 elsewhere → only object regions get gradient
    topk_logits = all_logits[topk_idx]
    loss = -torch.mean(topk_logits)

    # Gradient zeroing
    m.zero_grad()
    if img_tensor.grad is not None:
        img_tensor.grad.zero_()

    loss.backward()

    # Compute saliency per spatial location: L2 norm of gradient across channels
    saliency_maps = {}
    for i in range(3):
        key = f"scale_{i}"
        grad = feat_maps[key].grad
        if grad is None:
            # Fallback: use all-zeros
            _, _, h, w = feat_maps[key].shape
            saliency_maps[key] = torch.zeros(1, h, w)
        else:
            saliency = grad.norm(p=2, dim=1).detach().cpu()  # [1, H, W]
            saliency_maps[key] = saliency

    return saliency_maps


def fit_gmm(saliency_values: np.ndarray, random_state: int = 42, subsample: int = 50000):
    """
    Fit 2-component GMM on saliency scores via EM.

    Uses log-transform for better numerical stability with small values,
    and subsampling for performance.

    Returns:
        gmm: Fitted GaussianMixture model
        inlier_component: index of the high-mean (inlier) component
    """
    # Remove NaN/Inf and zero values (log(0) = -inf)
    saliency_values = saliency_values[np.isfinite(saliency_values)]
    saliency_values = saliency_values[saliency_values > 0]

    if len(saliency_values) < 10:
        raise ValueError(f"Too few valid saliency values: {len(saliency_values)}")

    # Log-transform for better GMM separation on small-valued distributions
    log_saliency = np.log(saliency_values)

    # Subsample for efficient GMM fitting
    if len(log_saliency) > subsample:
        rng = np.random.RandomState(random_state)
        indices = rng.choice(len(log_saliency), subsample, replace=False)
        log_saliency_sub = log_saliency[indices]
    else:
        log_saliency_sub = log_saliency

    X = log_saliency_sub.reshape(-1, 1)

    gmm = GaussianMixture(
        n_components=2,
        covariance_type="full",
        random_state=random_state,
        max_iter=300,
        n_init=5,
        init_params="kmeans",
    )
    gmm.fit(X)

    # The inlier component has the higher mean saliency
    means = gmm.means_.flatten()
    inlier_component = int(np.argmax(means))
    anomaly_component = 1 - inlier_component

    print(f"  GMM means (log space): [{means[0]:.4f}, {means[1]:.4f}]")
    print(f"  GMM means (raw):       [{np.exp(means[0]):.6f}, {np.exp(means[1]):.6f}]")
    print(f"  Inlier component: {inlier_component}")
    print(f"  Anomaly component: {anomaly_component}")
    print(f"  Weights: {gmm.weights_}")

    return gmm, inlier_component


def classify_saliency(saliency_map, gmm, inlier_component):
    """
    Classify each spatial location as inlier (1) or anomaly (0).
    Uses log-transform to match GMM fitting space.
    """
    h, w = saliency_map.shape
    flat = saliency_map.reshape(-1)

    # Use log-transform (matching fit_gmm), handling zeros
    flat_safe = np.where(flat > 0, flat, 1e-12)
    log_flat = np.log(flat_safe).reshape(-1, 1)

    posteriors = gmm.predict_proba(log_flat)  # [N, 2]
    inlier_prob = posteriors[:, inlier_component]
    inlier_mask = (inlier_prob >= 0.5).reshape(h, w)
    return inlier_mask


def masks_to_image_mask(masks_3scales, img_size=640):
    """
    Combine binary inlier masks from 3 scales into a single image-resolution mask.

    Strategy: if ANY scale says a pixel is an inlier, keep it.
    Only pixels that ALL scales classify as anomaly are painted.

    Args:
        masks_3scales: list of [H, W] bool arrays (True = inlier)
        img_size: output mask size

    Returns:
        image_mask: [img_size, img_size] bool (True = keep, False = paint gray)
    """
    combined = np.zeros((img_size, img_size), dtype=np.float32)
    count = np.zeros((img_size, img_size), dtype=np.float32)

    for mask in masks_3scales:
        h, w = mask.shape
        upsampled = cv2.resize(
            mask.astype(np.float32), (img_size, img_size), interpolation=cv2.INTER_NEAREST
        )
        combined += upsampled
        count += 1.0

    # Pixel is inlier if at least 1 scale says so
    image_mask = combined > 0

    return image_mask


def paint_background(img_rgb, keep_mask, fill_color=114):
    """
    Paint anomaly regions with fixed gray.

    Args:
        img_rgb: [H, W, 3] uint8 RGB image
        keep_mask: [H, W] bool (True = keep original, False = paint gray)
        fill_color: gray value (default 114 = YOLO dataset mean)

    Returns:
        purified: [H, W, 3] uint8 RGB image with background painted
    """
    purified = img_rgb.copy()
    purified[~keep_mask] = fill_color
    return purified


def select_calibration_images(data_dir: Path, num_images: int = 64, seed: int = 42):
    """Select calibration images deterministically."""
    all_images = sorted(data_dir.glob("*.jpg")) + sorted(data_dir.glob("*.png"))
    if len(all_images) < num_images:
        num_images = len(all_images)

    rng = random.Random(seed)
    selected = rng.sample(all_images, num_images)
    return sorted(selected)


def main():
    # ==================== Configuration ====================
    data_dir = Path("/home/paipaiqi01/workspace/data/spacer-merged_processed/images/train")
    model_path = "/home/paipaiqi01/workspace/InlierQExperience/model/spacer_640.pt"
    output_dir = Path("/home/paipaiqi01/workspace/InlierQExperience/outputs/data/spacer_purified")
    output_dir.mkdir(parents=True, exist_ok=True)

    num_calib = 64
    img_size = 640
    fill_color = 114  # YOLO standard gray (COCO mean)
    top_k_ratio = 0.05  # Top 5% confident positions as pseudo-labels
    seed = 42

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print("=" * 70)
    print("Phase A: InlierQ Spatial Purification of Calibration Dataset")
    print("=" * 70)

    # ==================== Load Model ====================
    print("\n[1/5] Loading FP32 YOLO model...")
    model, m = setup_model(model_path)
    detect = m.model[23]
    print(f"  Model: YOLOv8, strides={detect.stride.tolist()}, nc={detect.nc}")

    # ==================== Select Calibration Images ====================
    print(f"\n[2/5] Selecting {num_calib} calibration images...")
    calib_images = select_calibration_images(data_dir, num_calib, seed)
    print(f"  Selected {len(calib_images)} images")

    # Save image list for reproducibility
    list_file = output_dir / "calib_image_list.txt"
    with open(list_file, "w") as f:
        for p in calib_images:
            f.write(f"{p}\n")
    print(f"  Image list saved to {list_file}")

    # ==================== Compute Saliency Maps ====================
    print(f"\n[3/5] Computing gradient-aware saliency maps...")
    feat_maps, class_logits, handles = register_hooks(m, detect)

    all_saliency_values = []  # Collect all saliency scores for GMM fitting
    image_saliency_maps = {}  # image_path -> list of 3 saliency maps

    for img_path in tqdm(calib_images, desc="Processing images"):
        try:
            img_tensor, img_rgb = preprocess_image(img_path, img_size)

            saliency_maps = compute_saliency(
                img_tensor, m, feat_maps, class_logits, top_k_ratio
            )

            # Store per-image data
            maps_list = []
            for i in range(3):
                smap = saliency_maps[f"scale_{i}"].squeeze(0).numpy()
                maps_list.append(smap)
                all_saliency_values.append(smap.flatten())

            image_saliency_maps[str(img_path)] = maps_list

        except Exception as e:
            print(f"  ERROR processing {img_path}: {e}")
            continue

    # Clean up hooks
    for h in handles:
        h.remove()

    # ==================== EM-GMM Clustering ====================
    print(f"\n[4/5] Fitting EM-GMM on {len(all_saliency_values)} saliency value arrays...")
    all_saliency = np.concatenate([v.flatten() for v in all_saliency_values])
    all_saliency = all_saliency[np.isfinite(all_saliency)]
    print(f"  Total valid saliency values: {len(all_saliency):,}")
    print(f"  Saliency stats: min={all_saliency.min():.6f}, max={all_saliency.max():.6f}, "
          f"mean={all_saliency.mean():.6f}, std={all_saliency.std():.6f}")

    gmm, inlier_component = fit_gmm(all_saliency)

    # ==================== Generate Purified Images ====================
    print(f"\n[5/5] Generating purified calibration images...")
    total_kept_ratio = []

    for img_path in tqdm(calib_images, desc="Purifying images"):
        try:
            img_tensor, img_rgb = preprocess_image(img_path, img_size)
            maps_list = image_saliency_maps[str(img_path)]

            # Classify each scale's saliency map
            masks_3scales = []
            for smap in maps_list:
                inlier_mask = classify_saliency(smap, gmm, inlier_component)
                masks_3scales.append(inlier_mask)

            # Combine into image-level mask
            keep_mask = masks_to_image_mask(masks_3scales, img_size)

            # Paint background
            purified_img = paint_background(img_rgb, keep_mask, fill_color)

            # Save
            out_name = Path(img_path).stem + "_purified.jpg"
            out_path = output_dir / out_name
            purified_bgr = cv2.cvtColor(purified_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path), purified_bgr)

            # Statistics
            kept_ratio = keep_mask.mean()
            total_kept_ratio.append(kept_ratio)

        except Exception as e:
            print(f"  ERROR purifying {img_path}: {e}")
            continue

    # ==================== Summary ====================
    print(f"\n{'=' * 70}")
    print("Summary")
    print("=" * 70)
    print(f"  Output directory: {output_dir}")
    print(f"  Images processed: {len(total_kept_ratio)}")
    if total_kept_ratio:
        kept = np.array(total_kept_ratio)
        print(f"  Mean pixel retention: {kept.mean():.2%}")
        print(f"  Min/Max retention: {kept.min():.2%} / {kept.max():.2%}")
        print(f"  Mean anomaly painted: {(1 - kept.mean()):.2%}")
    print(f"\n  Purified calibration set ready at: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
