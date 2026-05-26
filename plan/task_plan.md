# Task Plan: 方案 A 工业极限加速版 — 剥离检测头 + 统一 Raw 路径公平对比

## Goal

针对 RK3588 (Rock 5T) 的硬件架构特点，彻底剥离模型导出时自带的端到端（o2o/o2m）内部排序算子，将实验组与对照组的输出路径统一锁定在最原始的卷积特征图（Raw Split）上。在保证全网络纯 INT8 均匀量化的物理约束下，利用 InlierQ 算法对校准集进行**空间主动提纯（消除范围膨胀）**。最终在板端跑出突破 100+ FPS 的工业级极限速度，并实现绝对严谨的精度（mAP）与吞吐量（FPS）的双重比拼。

## Current Phase

Phase E: RK3588 工业极限加速版板端评测

## Phases

### Phase A: 基于 InlierQ 的无监督空间提纯校准集生成 ✅

- [x] 提取现有的 64 张/300 张原始校准图片
- [x] 在 WSL 虚拟环境中，运行全精度（FP32）YOLO 模型，利用 InlierQ 算法计算校准图在中间特征层上的梯度感知体积显著性得分
- [x] 通过 EM 算法拟合双成分高斯混合模型，获取每个像素点的后验概率，圈定留存物集合 I
- [x] **核心降噪操作：** 编写 Python 脚本，读取掩码 I，将 64 张校准图片中的 Anomaly 区域（背景噪声、非目标大马路等干扰区）强行涂抹为固定灰色（114），使背景完全静态化
- [x] 产出并验证提纯校准集：保存至 `outputs/data/spacer_purified/`，视觉上确认只有物体被保留，背景被"抠除"
- **Status:** complete

### Phase B: 剥离后处理的纯净 Raw ONNX 导出 ✅

- [x] 修改 Ultralytics 导出参数，**彻底关闭 `end2end` 相关的 o2o 或 o2m 检测头结构**
- [x] 导出不带任何 Q/DQ 节点的、纯净的 FP32 原始检测头 ONNX
- [x] **输出节点规范：** 确保模型的输出回归到最原始的多尺度特征图（3 标尺 raw 输出：output0 [bs,5,80,80], output1 [bs,5,40,40], output2 [bs,5,20,20]）
- [x] 产出单一的黄金标准文件：`outputs/onnx/spacer_640_raw_pure.onnx`
- [x] **公平性绝对锚定：** 实验组与对照组**100% 共享这同一个 ONNX 文件**作为 RKNN 的编译源头，从根本上杜绝图优化和算子代差
- **Status:** complete

### Phase C: RKNN 同配置全网纯 INT8 双路转换

由于彻底拿掉了 ONNX 内部不合规的 Q/DQ 节点，在这一步我们将 `do_quantization` 统一开启为 `True`，让 `rknn-toolkit2` 的黑盒编译器在纯 INT8 算力下全速运转。

- [x] **C1: 对照组 RKNN 编译 (Baseline_Raw)**
  - 输入：`spacer_640_raw_pure.onnx` (738 KB, batch=1)
  - 校准集：**原始带复杂背景校准集** (64 张 640×640)
  - 参数：`do_quantization=True`，全网络 255 层卷积层层量化
  - 产出：`outputs/rknn/spacer_raw_baseline_int8.rknn` (4174 KB)

- [x] **C2: 实验组 RKNN 编译 (InlierQ_Purified_Raw)**
  - 输入：`spacer_640_raw_pure.onnx`（与 C1 相同）
  - 校准集：**Phase A 生成的背景涂灰提纯校准集** (64 张 640×640)
  - 参数：`do_quantization=True`，量化配置与 C1 **绝对逐层对齐**
  - 产出：`outputs/rknn/spacer_raw_inlierq_purified_int8.rknn` (4174 KB)

- **Status:** complete

- **Notes:** 两模型文件大小完全一致 (4174 KB)，仅校准数据集不同。输入输出均转为 int8 dtype，需在 Phase D 处理 dequant_outputs。

### Phase D: 评估脚本 Raw 路径适配 ✅

- [x] 复制 `eval/rknn-infer-test.py` 到项目并适配 3-output per-scale raw 格式
- [x] 新增 `prepare_raw_outputs()` — 将 [bs,5,H,W] per-scale 输出转置为 [bs,8400,5] 统一格式
- [x] 修复 dist2bbox 强制解码：`output_format=="raw"` 时跳过 auto-detect 直接启用
- [x] 修复 sigmoid 数值溢出：clip(-50,50) 避免 `exp(-scores)` 上溢
- [x] 修复 numpy API 兼容：`np.trapz` → `np.trapezoid`
- [x] 新增 `ONNXFallback` 后端 (`--onnx` flag)，支持无 RK3588 板时的本地 FP32 测试
- [x] 两组模型的 INT8 输出均通过 `dequant_outputs()` 自动反量化为 float32
- [x] 创建 `eval/run_comparison.py` — 一键运行 baseline vs InlierQ 对比评测
- [x] ONNX 回退模式验证：77 张测试图全流程跑通 (pre+infer+post+FPS+mAP)
- **Status:** complete

### Phase E: RK3588 工业极限加速版板端评测

- [ ] 将编译好的两组 `_raw_` 模型传至 RK3588 板端（运行 `rknn-toolkit-lite2`）
- [ ] 运行统一的性能与准度压榨测试：
  - 一键对比：`python eval/run_comparison.py`
  - 或单独跑：`python eval/rknn-infer-test.py --rknn outputs/rknn/spacer_raw_baseline_int8.rknn --data data.yaml --output-format raw --imgsz 640`
- **Status:** pending

## Key Questions for Report

1. **NPU 推理时间的解放：** 剥离了 o2o 头内部的排序算子后，两组模型的板端 Inference Time 是否同步暴跌到了工业级的 **2~5 ms** 级别（FPS 大幅飙升）？
2. **绝对对齐下的速度表现：** 在全网 102 层卷积完全纯 INT8 化且层数绝对相等的严苛约束下，实验组和对照组的 Inference Time 是否做到了完美的毫秒级对齐？
3. **纯粹量化算法带来的准度红利：** 在速度完全一模一样、不占任何结构和层数便宜的前提下，由于输入了纯净数据，实验组计算出来的 Scale 是否更合理？在严苛的 mAP@0.5:0.95 上究竟能比对照组高出多少百分点？

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| 彻底抛弃端到端（o2o/o2m）导出头 | 将排序/极大值筛选等 NPU 不擅长的非线性算子全部踢给 CPU 运行，拯救暴跌的板端 FPS |
| 两组模型 100% 共享全网纯净 ONNX | 消除由于插入 Q/DQ 节点导致硬件编译器融合策略（Opt2/Opt3）出现未知代差的巨大扰动 |
| 在源头数据层面完成 InlierQ 的注入 | 绕过 RKNN 工具链闭源的黑盒限制，将论文算法的知识提炼在提纯后的校准图片中，逼迫硬件量化器算出的参数向最优解收敛 |

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| 114 灰色填充导致边界处的卷积提取出现轻微人工断层 | 可能对极少量的特征边缘量化参数带来轻微干扰 | 如果发现 114 灰色填充不理想，可在 Phase A 中尝试引入 0（纯黑填充）或使用 spacer 数据集通道的全局均值进行动态填充，以平滑边缘 |
| 外部 CPU 解码函数对 YOLO 变体特征图排布匹配失败 | 导致 preds 依然为 0 | 提前使用 Netron 可视化导出的 `spacer_640_raw_pure.onnx`，数清最后一层卷积输出的 `anchors` 和 `strides` 映射关系，微调脚本中的 `dist2bbox` 循环边界 |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
|       | 1       |            |

## Notes

- Update phase status as you progress: pending → in_progress → complete
- Re-read this plan before major decisions (attention manipulation)
- Log ALL errors - they help avoid repetition
- Never repeat a failed action - mutate your approach instead
