# Task Plan: 方案 A 工业极限加速版 — 剥离检测头 + 统一 Raw 路径公平对比

## Goal

针对 RK3588 (Rock 5T) 的硬件架构特点，彻底剥离模型导出时自带的端到端（o2o/o2m）内部排序算子，将实验组与对照组的输出路径统一锁定在最原始的卷积特征图（Raw Split）上。在保证全网络纯 INT8 均匀量化的物理约束下，利用 InlierQ 算法对校准集进行**空间主动提纯（消除范围膨胀）**。最终在板端跑出突破 100+ FPS 的工业级极限速度，并实现绝对严谨的精度（mAP）与吞吐量（FPS）的双重比拼。

## Current Phase

Phase A: 提纯校准数据集（Purified Calibration Dataset）生成

## Phases

### Phase A: 基于 InlierQ 的无监督空间提纯校准集生成 🔄

- [ ] 提取你现有的 64 张/300 张原始校准图片 。  
- [ ] 在 WSL 虚拟环境中，运行全精度（FP32）YOLO 模型，利用 InlierQ 算法计算校准图在中间特征层上的梯度感知体积显著性得分 。  
- [ ] 通过 EM 算法拟合双成分高斯混合模型，获取每个像素点的后验概率，圈定留存物集合 $\mathcal{I}$ 。  
- [ ] **核心降噪操作：** 编写 Python 脚本，读取掩码 $\mathcal{I}$，将 64 张校准图片中的 **Anomaly 区域（背景噪声、非目标大马路等干扰区）强行涂抹为固定灰色（114）**，使背景完全静态化。
- [ ] 产出并验证提纯校准集：保存至 `outputs/data/spacer_purified/`，视觉上确认只有物体被保留，背景被“抠除”。
- **Status:** pending

### Phase B: 剥离后处理的纯净 Raw ONNX 导出 🔄

- [ ] 修改 Ultralytics 导出参数，**彻底关闭 `end2end` 相关的 o2o 或 o2m 检测头结构**。
- [ ] 导出不带任何 Q/DQ 节点的、纯净的 FP32 原始检测头 ONNX。
- [ ] **输出节点规范：** 确保模型的输出回归到最原始的多尺度特征图（例如 YOLO 经典的 3 标尺原始解算输出格式，或 Split 拆分后的纯卷积输出张量）。
- [ ] 产出单一的黄金标准文件：`outputs/onnx/spacer_640_raw_pure.onnx`。
- [ ] **公平性绝对锚定：** 实验组与对照组**100% 共享这同一个 ONNX 文件**作为 RKNN 的编译源头，从根本上杜绝图优化和算子代差。
- **Status:** pending

### Phase C: RKNN 同配置全网纯 INT8 双路转换 🔄

由于彻底拿掉了 ONNX 内部不合规的 Q/DQ 节点，在这一步我们将 `do_quantization` 统一开启为 `True`，让 `rknn-toolkit2` 的黑盒编译器在纯 INT8 算力下全速运转。

- [ ] **C1: 对照组 RKNN 编译 (Baseline_Raw)**

  - 输入：`spacer_640_raw_pure.onnx`
  - 校准集：**原始带复杂背景校准集**
  - 参数：`do_quantization=True`，全网络 102 层卷积层层量化。
  - 产出：`outputs/rknn/spacer_raw_baseline_int8.rknn`

- [ ] **C2: 实验组 RKNN 编译 (InlierQ_Purified_Raw)**

  - 输入：`spacer_640_raw_pure.onnx`（与 C1 相同）
  - 校准集：**Phase A 生成的背景涂黑提纯校准集**
  - 参数：`do_quantization=True`，量化配置与 C1 **绝对逐层对齐**。
  - 产出：`outputs/rknn/spacer_raw_inlierq_purified_int8.rknn`

- **Status:** pending

- 

  **Notes:** 此时 RKNN 在编译实验组时，由于输入背景完全没有动态激活，其内部统计出来的各层特征图 Scale 边界将自发完成“消除范围膨胀”的优化 。  

### Phase D: 评估脚本 Raw 路径适配 🔄

- [ ] 修改 `eval/rknn-infer-test.py` 脚本，将 `--output-format` 切换为 `raw` 模式。
- [ ] 激活并对齐脚本中第 `224` 行的 **`YOLOv8 dist2bbox` 统一公式解码逻辑**。
- [ ] 确保两组模型的 NPU 输出（均无后处理，仅输出原始卷积数据）进入**完全相同的 C++ 或 Python 外部 CPU NMS 过滤函数中**。
- [ ] 确认开启 `dequant_outputs` 函数，两组纯 INT8 模型的输出数据在 CPU 计算前都通过 `rknn.query(query_type="output_attr")` 自动反量化为 float32。
- **Status:** pending

### Phase E: RK3588 工业极限加速版板端评测 🔄

- [ ] 将编译好的两组 `_raw_` 模型传至 RK3588 板端（运行 `rknn-toolkit-lite2`）。

- [ ] 运行统一的性能与准度压榨测试：

  Bash

  ```
  # 运行对照组测试
  python eval/rknn-infer-test.py --rknn outputs/rknn/spacer_raw_baseline_int8.rknn --data data-spacer.yaml --output-format raw --imgsz 640
  
  # 运行实验组测试
  python eval/rknn-infer-test.py --rknn outputs/rknn/spacer_raw_inlierq_purified_int8.rknn --data data-spacer.yaml --output-format raw --imgsz 640
  ```

- **Status:** pending

## Key Questions for Report

1. **NPU 推理时间的解放：** 剥离了 o2o 头内部的排序算子后，两组模型的板端 Inference Time 是否同步暴跌到了工业级的 **$2 \sim 5\text{ ms}$** 级别（FPS 大幅飙升）？
2. **绝对对齐下的速度表现：** 在全网 102 层卷积完全纯 INT8 化且层数绝对相等的严苛约束下，实验组和对照组的 Inference Time 是否做到了完美的毫秒级对齐？
3. **纯粹量化算法带来的准度红利：** 在速度完全一模一样、不占任何结构和层数便宜的前提下，由于输入了纯净数据，实验组计算出来的 Scale 是否更合理？在严苛的 mAP@0.5:0.95 上究竟能比对照组高出多少百分点？

## Decisions Made

| **Decision**                      | **Rationale**                                                |
| --------------------------------- | ------------------------------------------------------------ |
| 彻底抛弃端到端（o2o/o2m）导出头   | 将排序/极大值筛选等 NPU 不擅长的非线性算子全部踢给 CPU 运行，拯救暴跌的板端 FPS。 |
| 两组模型 100% 共享全网纯净 ONNX   | 消除由于插入 Q/DQ 节点导致硬件编译器融合策略（Opt2/Opt3）出现未知代差的巨大扰动。 |
| 在源头数据层面完成 InlierQ 的注入 | 绕过 RKNN 工具链闭源的黑盒限制，将论文算法的知识提炼在提纯后的校准图片中，逼迫硬件量化器算出的参数向最优解收敛。 |

## Risks & Mitigations

| **Risk**                                         | **Impact**                                 | **Mitigation**                                               |
| ------------------------------------------------ | ------------------------------------------ | ------------------------------------------------------------ |
| 114 灰色填充导致边界处的卷积提取出现轻微人工断层 | 可能对极少量的特征边缘量化参数带来轻微干扰 | 如果发现 114 灰色填充不理想，可在 Phase A 中尝试引入 0（纯黑填充）或使用 spacer 数据集通道的全局均值进行动态填充，以平滑边缘。 |
| 外部 CPU 解码函数对 YOLO 变体特征图排布匹配失败  | 导致 preds 依然为 0                        | 提前使用 Netron 可视化导出的 `spacer_640_raw_pure.onnx`，数清最后一层卷积输出的 `anchors` 和 `strides` 映射关系，微调脚本中的 `dist2bbox` 循环边界。 |