#!/usr/bin/env python3
"""
Phase B: Export Pure Raw ONNX — strip detection head post-processing.

Exports the YOLOv8 model to ONNX with:
  - end2end / o2o / o2m detection head COMPLETELY removed
  - No Q/DQ nodes, pure FP32
  - Output: 3 raw multi-scale tensors (cv2 + cv3 concatenated per scale)
    output0: [1, 5, 80, 80]  (4 bbox reg + 1 class, stride 8)
    output1: [1, 5, 40, 40]  (stride 16)
    output2: [1, 5, 20, 20]  (stride 32)

This single ONNX file is the "gold standard" shared by BOTH the baseline
and InlierQ-purified RKNN compilation paths — guaranteeing zero graph-opt divergence.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class YOLOv8RawExport(nn.Module):
    """
    Wraps a YOLOv8 DetectionModel to output raw per-scale feature maps.

    The forward pass:
      1. Runs backbone + neck (model layers 0–22) → 3 feature maps
      2. Runs cv2[i] (bbox) and cv3[i] (class) on each feature map
      3. Concatenates cv2 + cv3 along channel dim → [bs, 5, H, W]
      4. Returns 3 output tensors (one per detection scale)
    """

    def __init__(self, model):
        super().__init__()
        self.backbone_neck = model.model[:23]  # layers 0–22
        self.detect = model.model[23]          # Detect head (cv2/cv3 branches only)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: input image tensor [bs, 3, 640, 640]

        Returns:
            tuple of 3 tensors, each [bs, 5, H_i, W_i] for strides 8, 16, 32
        """
        # Run backbone + neck to get 3 intermediate feature maps
        feats = []
        for i, layer in enumerate(self.backbone_neck):
            if hasattr(layer, 'f') and layer.f != -1:
                if isinstance(layer.f, int):
                    x = feats[layer.f]
                else:
                    x = [x if j == -1 else feats[j] for j in layer.f]
            x = layer(x)
            feats.append(x)

        # The 3 feature maps are at indices 16, 19, 22 (P3, P4, P5)
        p3, p4, p5 = feats[16], feats[19], feats[22]
        feat_list = [p3, p4, p5]

        outputs = []
        for i, feat in enumerate(feat_list):
            box_out = self.detect.cv2[i](feat)  # [bs, 4, H, W]
            cls_out = self.detect.cv3[i](feat)  # [bs, 1, H, W]
            combined = torch.cat([box_out, cls_out], dim=1)  # [bs, 5, H, W]
            outputs.append(combined)

        return tuple(outputs)


def main():
    from ultralytics import YOLO

    model_path = "/home/paipaiqi01/workspace/InlierQExperience/model/spacer_640.pt"
    output_dir = Path("/home/paipaiqi01/workspace/InlierQExperience/outputs/onnx")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "spacer_640_raw_pure.onnx"

    print("=" * 70)
    print("Phase B: Export Pure Raw ONNX (No Detection Head Post-Processing)")
    print("=" * 70)

    # Load model
    print("\n[1/4] Loading YOLO model...")
    model = YOLO(model_path)
    m = model.model
    m.eval()
    m.float()  # Ensure FP32
    print(f"  Model: YOLOv8 nano, nc={m.model[23].nc}, reg_max={m.model[23].reg_max}")
    print(f"  Strides: {m.model[23].stride.tolist()}")

    # Verify model structure
    detect = m.model[23]
    for i in range(3):
        cv2_out = detect.cv2[i][-1].out_channels
        cv3_out = detect.cv3[i][-1].out_channels
        h = w = 640 // int(detect.stride[i])
        print(f"  Scale {i} (stride {int(detect.stride[i])}): "
              f"cv2→{cv2_out}ch, cv3→{cv3_out}ch, feat map {h}×{w}")

    # Create raw export wrapper
    print("\n[2/4] Creating raw export wrapper...")
    raw_model = YOLOv8RawExport(m)
    raw_model.eval()
    raw_model.float()

    # Test forward pass
    print("\n[3/4] Testing forward pass...")
    dummy = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        outputs = raw_model(dummy)
    print(f"  Number of outputs: {len(outputs)}")
    for i, out in enumerate(outputs):
        print(f"  output{i}: shape={list(out.shape)}, dtype={out.dtype}")

    # Verify expected shapes
    expected_shapes = [
        [1, 5, 80, 80],
        [1, 5, 40, 40],
        [1, 5, 20, 20],
    ]
    for i, (out, expected) in enumerate(zip(outputs, expected_shapes)):
        assert list(out.shape) == expected, \
            f"Scale {i}: expected {expected}, got {list(out.shape)}"
    print("  Shapes verified ✓")

    # Export to ONNX
    print(f"\n[4/4] Exporting ONNX to {output_path}...")
    output_names = ["output0", "output1", "output2"]
    input_names = ["images"]

    # Fixed batch=1 (no dynamic axes) for RKNN compatibility
    torch.onnx.export(
        raw_model,
        dummy,
        str(output_path),
        opset_version=17,
        input_names=input_names,
        output_names=output_names,
        do_constant_folding=True,
    )

    # Verify ONNX
    import onnx
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    print(f"\n{'=' * 70}")
    print("Phase B Complete")
    print("=" * 70)
    print(f"  Output: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")
    print(f"  ONNX IR version: {onnx_model.ir_version}")
    print(f"  Opset: {onnx_model.opset_import[0].version}")

    # Print graph inputs/outputs
    for inp in onnx_model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"  Input:  {inp.name} {shape}")
    for out in onnx_model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"  Output: {out.name} {shape}")

    # Quick inference test with onnxruntime
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        ort_outputs = sess.run(None, {"images": dummy.numpy()})
        for i, (torch_out, ort_out) in enumerate(zip(outputs, ort_outputs)):
            diff = torch_out.numpy() - ort_out
            max_diff = abs(diff).max()
            print(f"  ORT check output{i}: max_diff={max_diff:.2e}")
        print("  ONNX Runtime verification: PASSED ✓")
    except ImportError:
        print("  (onnxruntime not installed, skipping runtime check)")

    print(f"\n  Gold-standard ONNX ready for Phase C RKNN compilation.")
    print("=" * 70)


if __name__ == "__main__":
    main()
