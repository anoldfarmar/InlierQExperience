#!/usr/bin/env python3
"""
Phase E: Run baseline vs InlierQ purified INT8 model comparison on RK3588.

Usage (on RK3588 board):
  conda run -n rknn python eval/run_comparison.py

This script runs the EXACT same decode/NMS/metrics pipeline on both models,
ensuring a fair comparison where the ONLY difference is calibration data quality.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = "/home/paipaiqi01/workspace/data/spacer-merged_processed/data.yaml"

MODELS = {
    "baseline": PROJECT_ROOT / "outputs/rknn/spacer_raw_baseline_int8.rknn",
    "inlierq": PROJECT_ROOT / "outputs/rknn/spacer_raw_inlierq_purified_int8.rknn",
}

EVAL_SCRIPT = Path(__file__).resolve().parent / "rknn-infer-test.py"

COMMON_ARGS = [
    "--data", DATA_YAML,
    "--split", "test",
    "--imgsz", "640",
    "--output-format", "raw",
    "--conf", "0.001",
    "--iou", "0.6",
    "--max-det", "300",
    "--warmup", "10",
    "--target", "rk3588",
]


def run_eval(name, rknn_path):
    print(f"\n{'=' * 70}")
    print(f"Running: {name}")
    print(f"Model: {rknn_path}")
    print(f"{'=' * 70}")

    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--rknn", str(rknn_path),
        *COMMON_ARGS,
    ]
    result = subprocess.run(cmd, capture_output=False, cwd=str(PROJECT_ROOT))
    return result.returncode


def main():
    for name in ["baseline", "inlierq"]:
        rknn_path = MODELS[name]
        if not rknn_path.exists():
            print(f"SKIP {name}: model not found at {rknn_path}")
            continue
        ret = run_eval(name, rknn_path)
        if ret != 0:
            print(f"ERROR: {name} evaluation failed with code {ret}")

    print(f"\n{'=' * 70}")
    print("Comparison complete.")
    print("Compare the mAP@0.5:0.95 and FPS values above.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
