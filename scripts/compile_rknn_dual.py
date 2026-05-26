#!/usr/bin/env python3
"""
Phase C: RKNN Dual-Path INT8 Compilation (Baseline vs InlierQ).

Both paths share the identical ONNX and identical quantization config.
The ONLY difference is the calibration dataset:
  - C1 (Baseline):      original images with full background
  - C2 (InlierQ):       Phase A purified images (background painted gray 114)

This ensures any mAP/FPS differences are attributable SOLELY to
calibration data quality — the core claim of InlierQ.
"""

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rknn.api import RKNN


ONNX_PATH = "/home/paipaiqi01/workspace/InlierQExperience/outputs/onnx/spacer_640_raw_pure.onnx"
OUTPUT_DIR = Path("/home/paipaiqi01/workspace/InlierQExperience/outputs/rknn")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Calibration image directories
ORIG_DIR = "/home/paipaiqi01/workspace/InlierQExperience/outputs/data/spacer_original_640"
PURIFIED_DIR = "/home/paipaiqi01/workspace/InlierQExperience/outputs/data/spacer_purified"

# ONNX output names (must match export_raw_onnx.py)
OUTPUT_NAMES = ["output0", "output1", "output2"]

# ── Common RKNN config for RK3588 ──────────────────────────────────
RKNN_CONFIG = {
    "target_platform": "rk3588",
    "quantized_dtype": "w8a8",          # INT8 weights + INT8 activations
    "quantized_algorithm": "normal",
    "quantized_method": "channel",
    "optimization_level": 3,
    "mean_values": [[0, 0, 0]],
    "std_values": [[255, 255, 255]],    # normalize [0,255] → [0,1]
    "quant_img_RGB2BGR": False,
    "single_core_mode": False,
}


def create_dataset_txt(image_dir: str, txt_path: str):
    """Create a dataset.txt file listing all calibration images."""
    img_dir = Path(image_dir)
    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    with open(txt_path, "w") as f:
        for img in images:
            f.write(f"{img}\n")
    return str(txt_path), len(images)


def compile_rknn(onnx_path: str, dataset_txt: str, output_path: str, label: str):
    """
    Compile ONNX → RKNN with INT8 quantization.

    Args:
        onnx_path:   Path to shared ONNX model
        dataset_txt: Path to calibration dataset txt file
        output_path: Output RKNN model path
        label:       Human-readable label for logging

    Returns:
        True on success, False on failure
    """
    print(f"\n{'─' * 60}")
    print(f"  Compiling: {label}")
    print(f"  ONNX:      {onnx_path}")
    print(f"  Dataset:   {dataset_txt}")
    print(f"  Output:    {output_path}")
    print(f"{'─' * 60}")

    rknn = RKNN(verbose=False)

    # Step 1: Config
    print("  [1/4] Configuring RKNN...")
    rknn.config(**RKNN_CONFIG)
    print("         Done.")

    # Step 2: Load ONNX
    print("  [2/4] Loading ONNX model...")
    ret = rknn.load_onnx(
        model=onnx_path,
        input_size_list=[[1, 3, 640, 640]],
    )
    if ret != 0:
        print(f"  ERROR: load_onnx failed with ret={ret}")
        rknn.release()
        return False
    print(f"         Done (ret={ret}).")

    # Step 3: Build with quantization
    print("  [3/4] Building RKNN model (INT8 quantization)...")
    t0 = time.time()
    ret = rknn.build(
        do_quantization=True,
        dataset=dataset_txt,
    )
    elapsed = time.time() - t0
    if ret != 0:
        print(f"  ERROR: build failed with ret={ret}")
        rknn.release()
        return False
    print(f"         Done in {elapsed:.1f}s (ret={ret}).")

    # Step 4: Export
    print("  [4/4] Exporting RKNN model...")
    ret = rknn.export_rknn(output_path)
    if ret != 0:
        print(f"  ERROR: export_rknn failed with ret={ret}")
        rknn.release()
        return False

    file_size = Path(output_path).stat().st_size / 1024
    print(f"         Done. File: {output_path} ({file_size:.1f} KB)")

    rknn.release()
    return True


def main():
    print("=" * 70)
    print("Phase C: RKNN Dual-Path INT8 Compilation")
    print("=" * 70)
    print(f"\n  Target:  RK3588")
    print(f"  ONNX:    {ONNX_PATH}")
    print(f"  Quant:   w8a8 (full INT8)")
    print(f"  Outputs: {OUTPUT_NAMES}")

    # ── Prepare dataset files ──
    print("\n── Preparing calibration datasets ──")

    baseline_txt = str(OUTPUT_DIR / "dataset_baseline.txt")
    _, n_baseline = create_dataset_txt(ORIG_DIR, baseline_txt)
    print(f"  Baseline: {n_baseline} images → {baseline_txt}")

    inlierq_txt = str(OUTPUT_DIR / "dataset_inlierq.txt")
    _, n_inlierq = create_dataset_txt(PURIFIED_DIR, inlierq_txt)
    print(f"  InlierQ:  {n_inlierq} images → {inlierq_txt}")

    # ── C1: Baseline compilation ──
    print(f"\n{'=' * 70}")
    print("C1: Baseline (Original Calibration)")
    print("=" * 70)

    baseline_rknn = str(OUTPUT_DIR / "spacer_raw_baseline_int8.rknn")
    success_baseline = compile_rknn(
        onnx_path=ONNX_PATH,
        dataset_txt=baseline_txt,
        output_path=baseline_rknn,
        label="C1: Baseline_Raw (original calibration)",
    )

    # ── C2: InlierQ compilation ──
    print(f"\n{'=' * 70}")
    print("C2: InlierQ (Purified Calibration)")
    print("=" * 70)

    inlierq_rknn = str(OUTPUT_DIR / "spacer_raw_inlierq_purified_int8.rknn")
    success_inlierq = compile_rknn(
        onnx_path=ONNX_PATH,
        dataset_txt=inlierq_txt,
        output_path=inlierq_rknn,
        label="C2: InlierQ_Purified_Raw (purified calibration)",
    )

    # ── Summary ──
    print(f"\n{'=' * 70}")
    print("Phase C Summary")
    print("=" * 70)
    if success_baseline:
        size = Path(baseline_rknn).stat().st_size / 1024
        print(f"  ✓ C1 Baseline: {baseline_rknn} ({size:.1f} KB)")
    else:
        print(f"  ✗ C1 Baseline: FAILED")

    if success_inlierq:
        size = Path(inlierq_rknn).stat().st_size / 1024
        print(f"  ✓ C2 InlierQ:  {inlierq_rknn} ({size:.1f} KB)")
    else:
        print(f"  ✗ C2 InlierQ:  FAILED")

    if success_baseline and success_inlierq:
        print(f"\n  Both models ready for Phase E evaluation.")
        print(f"  Shared ONNX source: {ONNX_PATH}")
        print(f"  Identical compile config — only calibration data differs.")
    else:
        print(f"\n  WARNING: One or both compilations failed. Check errors above.")

    print("=" * 70)


if __name__ == "__main__":
    main()
