# InlierQ Experience — 工业极限加速版

基于 InlierQ 算法的无监督校准集提纯 + YOLOv8 Raw ONNX 导出 + RK3588 纯 INT8 量化部署全流程。

## 核心思路

**"借鸡生蛋"策略**: RKNN 工具链是闭源黑盒，无法直接干预其内部量化参数计算。因此将 InlierQ 的"知识"提前注入到校准图片中（背景涂灰），使闭源编译器在统计激活值范围时，自动排除背景噪声的干扰 → Scale 参数自然收敛到更优值。

```
InlierQ 论文洞察                   本项目落地方式
─────────────────                ─────────────────
FP32模型已训练得很好    ──→   用模型自身预测热力图作为"伪标签"
EM聚类分离 Inlier/Anomaly  ──→   背景Anomaly区域涂灰(114)
仅对Inlier集合优化量化参数 ──→   编译器在提纯数据上统计Scale
```

## 项目结构

```
InlierQExperience/
├── plan/                          # 规划文档
│   ├── task_plan.md               # 5阶段任务计划
│   ├── progress.md                # 进度日志（含错误记录）
│   └── findings.md                # 研究发现与技术决策
├── paper/                         # 论文与笔记
│   ├── INLIER-CENTRIC POST-TRAINING QUANTIZATION.pdf
│   └── note_26_05.md
├── model/
│   └── spacer_640.pt              # YOLOv8 nano (nc=1, reg_max=1)
├── scripts/                       # 核心执行脚本
│   ├── inlierq_purify.py          # Phase A: InlierQ 校准集提纯
│   ├── export_raw_onnx.py         # Phase B: 剥离检测头的ONNX导出
│   └── compile_rknn_dual.py       # Phase C: 双路RKNN INT8编译
├── eval/                          # 评估工具
│   ├── rknn-infer-test.py         # 适配3-output raw格式的评估脚本
│   ├── run_comparison.py          # 一键baseline vs InlierQ对比
│   ├── generate_comparison.py     # 结果表格生成
│   └── model_comparison.xlsx      # 板端实测对比结果
└── outputs/                       # 产出物
    ├── onnx/
    │   └── spacer_640_raw_pure.onnx    # 黄金标准ONNX (738KB)
    └── rknn/
        ├── spacer_raw_baseline_int8.rknn          # 对照组 (4174KB)
        └── spacer_raw_inlierq_purified_int8.rknn   # 实验组 (4174KB)
```

## 实验管线 (Phase A → E)

### Phase A — InlierQ 校准集提纯 ✅

从 569 张训练图中随机选取 64 张，利用梯度感知体积显著性得分 + EM 双成分 GMM 进行 Inlier/Anomaly 分离，将 Anomaly 区域填充为灰色 (114)。

| 指标 | 值 |
|------|-----|
| 平均涂灰率 | 36.6% |
| 检测保留率 | 98.4% (63/64) |
| GMM Inlier mean | 0.0015 (39.2%) |
| GMM Anomaly mean | 0.00004 (60.8%) |

### Phase B — Raw ONNX 导出 ✅

通过 `YOLOv8RawExport` 包装器，跳过 Detect 头的 `_inference` (decode+NMS)，仅输出 3 个 per-scale 原始卷积结果：

| 输出 | Shape | 含义 |
|------|-------|------|
| output0 | [1, 5, 80, 80] | stride 8, 4 bbox reg + 1 class |
| output1 | [1, 5, 40, 40] | stride 16 |
| output2 | [1, 5, 20, 20] | stride 32 |

实验组与对照组 **100% 共享此 ONNX** 作为 RKNN 编译源头，消除图结构差异带来的编译代差。

### Phase C — RKNN INT8 双路编译 ✅

统一配置（`w8a8`, `optimization_level=3`），仅校准集不同：

| 模型 | 校准集 | 大小 |
|------|--------|------|
| spacer_raw_baseline_int8.rknn | 64张原始图 | 4174 KB |
| spacer_raw_inlierq_purified_int8.rknn | 64张InlierQ提纯图 | 4174 KB |

### Phase D — 评估脚本适配 ✅

关键适配：
- `prepare_raw_outputs()`: [bs,5,H,W] → transpose → [bs,8400,5] 统一格式
- `--output-format raw`: 强制启用 dist2bbox 解码（绕过启发式检测失效问题）
- sigmoid 数值稳定: clip(-50,50) 防溢出
- `ONNXFallback`: 无板端时的本地 FP32 测试模式

### Phase E — RK3588 板端评测 ✅

## 实验结果 (W8A8)

| 指标 | Baseline | InlierQ | Δ |
|------|----------|---------|---|
| mAP@0.5 | 0.9764 | **0.9950** | +1.90% |
| mAP@0.5:0.95 | **0.6549** | 0.6514 | -0.53% |
| Precision | 0.9837 | **0.9965** | +1.30% |
| Recall | 0.9861 | **1.0000** | +1.41% |
| Inference | **22.53 ms** | 23.42 ms | +3.95% |
| FPS | **36.91** | 35.51 | -3.79% |

## 为什么 W8A8 下 InlierQ 优势有限？

1. **W8A8 量化分辨率充足**: 256 级对单目标 nano 模型的动态范围已足够，背景噪声对 Scale 的污染程度有限
2. **单目标场景异常值少**: spacer 航拍数据背景相对均匀，InlierQ 的 Inlier/Anomaly 分离空间不足（涂灰率仅 36.6%）
3. **天花板效应**: baseline 已达 0.976 mAP@0.5，几乎没有提升空间

## 推荐下一步实验

**W4A4 极限量化** 是论文中 InlierQ 的主要增益区间（仅 16 级量化分辨率，背景噪声每污染 1 级就损失 6.25% 的精度）：

```python
# compile_rknn_dual.py 中改一行:
"quantized_dtype": "w4a4",  # 原 "w8a8"
```

预期 W4A4 下 baseline 回落至 ~0.85 mAP@0.5，InlierQ 提纯后的 Scale 优化空间被充分释放，预期提升 5%+。

## 关键技术决策

| 决策 | 原因 |
|------|------|
| 数据层面注入 InlierQ（非修改量化器） | RKNN 闭源，无法干预内部量化参数计算 |
| 实验组/对照组共享同一 ONNX | 消除图结构差异带来的编译器融合策略代差 |
| 剥离端到端检测头 | NPU 不擅长排序/NMS 等非线性算子，交给 CPU |
| 114 灰填充 Anomaly | 接近 COCO 通道均值，边界过渡平滑 |
| BCE loss → `-mean(topk_logits)` | 修复梯度方向反转（背景>目标）的致命 Bug |

## Bug 修复记录

| Bug | 根因 | 修复 |
|-----|------|------|
| 目标被错误涂灰 | BCE loss 对高置信度目标梯度≈0，背景梯度更大 | 改用 `-mean(topk_logits)` 直接最大化 top-K |
| GMM 拟合 53.7w 样本慢/不稳定 | 大矩阵+极端小值 | log-transform + subsample 5w |
| ONNX 不被 RKNN 加载 | onnx>=1.17 移除 `onnx.mapping` | downgrade onnx→1.16.1 |
| 动态 batch 不支持 | RKNN 不支持命名动态维度 | 固定 batch=1, 移除 dynamic_axes |
| dist2bbox 解码未触发 | auto-detect 依赖 `boxes.max()<50`，大 logits 判定失败 | `--output-format raw` 强制解码 |
| sigmoid 全 1.0 | `exp(-(-377))` 上溢 | clip(-50, 50) |
| mAP 计算崩溃 | numpy 2.x 移除 `np.trapz` | 改用 `np.trapezoid` |

## 环境

| 环境 | 用途 |
|------|------|
| `yolo26` | PyTorch 2.12, Ultralytics 8.4.51, ONNX export |
| `rknn` | rknn-toolkit2 2.3.2, onnx 1.16.1, RKNN 编译 |

## 快速复现

```bash
# Phase A: 校准集提纯
conda run -n yolo26 python scripts/inlierq_purify.py

# Phase B: ONNX 导出
conda run -n yolo26 python scripts/export_raw_onnx.py

# Phase C: RKNN 双路编译
conda run -n rknn python scripts/compile_rknn_dual.py

# Phase D+E: 板端评测 (需 RK3588 连接)
conda run -n rknn python eval/run_comparison.py

# 本地 ONNX 验证 (无需板端)
conda run -n yolo26 python eval/rknn-infer-test.py \
  --rknn outputs/rknn/spacer_raw_baseline_int8.rknn \
  --onnx outputs/onnx/spacer_640_raw_pure.onnx \
  --data /path/to/data.yaml --output-format raw --imgsz 640
```
