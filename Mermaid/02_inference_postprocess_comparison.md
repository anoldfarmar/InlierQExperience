根据你提供的 `plan.md`（方案 A 工业极限加速版）以及 `02_inference_postprocess_comparison.md` 的既有模板，新方案的核心逻辑已经发生了本质变化：**实验组与对照组完全剥离了 `end2end` 后处理头，100% 共享同一个 Raw 纯净 ONNX，仅在 RKNN 编译时的校准数据集上做“无监督空间提纯”的变量控制。**

这意味着在新的架构下，两组模型在 NPU 内部的拓扑结构、算子支持、输出 Tensor 形状以及板端推理时间（Inference Time）理论上将实现**绝对对齐（毫秒级无缝同步）**，而主要的解码工作全部平移到了外部 CPU 上。

以下是为你重构的全新 **`02_inference_postprocess_comparison.md`**。你可以通过这个结构清晰地审视新计划的推理流是否严谨、合理：

# Inference And Post-process Comparison (方案 A 工业极限加速版)

本篇文档对比了 **方案 A 工业极限加速版** 中 `Baseline_Raw`（对照组）与 `InlierQ_Purified_Raw`（实验组）的板端推理与后处理流程。

核心变革在于：**彻底剥离了 NPU 不擅长的端到端（o2o/o2m）排序与极大值筛选算子，两组模型 100% 共享同一个不带 Q/DQ 节点的纯净 Raw ONNX 文件。** 唯一的变量在于校准集是否经过 InlierQ 空间提纯。由此，两组模型在板端的 `Inference` 路径完全并轨，仅在反量化与 CPU 后处理侧表现出纯粹的精度红利。

## 总览

代码段

```mermaid
flowchart TD
    A["Input image"] --> B["Preprocess<br/>letterbox + RGB + batch"]

    B --> C1["Baseline_Raw RKNN<br/>(原始带背景校准集编译)"]
    B --> C2["InlierQ_Purified_Raw RKNN<br/>(空间提纯校准集编译)"]

    subgraph NPU_Execution ["NPU 绝对对齐极速推理 (全网络纯 INT8 均匀量化)"]
        C1 --> D1["NPU Inference<br/>(Backbone + Neck + Raw Detect Head)"]
        C2 --> D2["NPU Inference<br/>(Backbone + Neck + Raw Detect Head)"]
    end

    D1 --> E1["Raw Split Outputs<br/>boxes [1,4,8400]<br/>scores [1,1,8400]"]
    D2 --> E2["Raw Split Outputs<br/>boxes [1,4,8400]<br/>scores [1,1,8400]"]

    subgraph CPU_Execution ["统一 CPU 后处理路径 (Adapt adapt adaptation)"]
        E1 & E2 --> F0["rknn.query(output_attr)<br/>自动反量化至 FP32"]
        F0 --> F1["YOLOv8 dist2bbox<br/>第 224 行公式解码"]
        F1 --> F2["Confidence Filter<br/>(置信度阈值过滤)"]
        F2 --> F3["External CPU NMS<br/>(极大值抑制过滤)"]
        F3 --> F4["Scale boxes to original image<br/>(映射回原图)"]
    end

    F4 --> G["Final Detections<br/>xyxy + score + class"]

    D1 -. "理论预期 NPU 耗时<br/>2 ~ 5 ms (工业极限速度)" .-> H1["极速对齐推理"]
    D2 -. "理论预期 NPU 耗时<br/>2 ~ 5 ms (与对照组完全一致)" .-> H1
    F1 -. "CPU 承担主要解码工作" .-> H2["纯卷积输出保障 NPU 吞吐量"]
```

## 绝对对齐的并轨双路时序 (Sequence Diagram)

由于两组模型在网络拓扑结构上具有 **100% 的同源性**，其在板端（`rknn-toolkit-lite2`）的时序行为完全一致。

代码段

```mermaid
sequenceDiagram
    participant Img as Image (原图)
    participant Pre as Preprocess (输入预处理)
    participant NPU as RK3588 NPU (纯 INT8 均匀量化)
    participant Out as Raw Split Tensors (未解码张量)
    participant CPU as External CPU (Python/C++ 后处理)
    participant Det as Final Detections (最终检测框)

    Img->>Pre: cv2.imread + letterbox(640)
    Pre->>NPU: input [1,640,640,3]
    
    Note over NPU: 彻底关闭 end2end, 踢出 TopK/Gather/Slice<br/>全网 102 层卷积层层量化全速运转
    
    NPU->>NPU: Main Model Body (纯类卷积计算)
    NPU-->>Out: boxes [1,4,8400] (INT8)
    NPU-->>Out: scores [1,1,8400] (INT8)
    
    Note over CPU: 激活 dequant_outputs 函数
    Out->>CPU: rknn.query() 自动反量化至 FP32
    
    CPU->>CPU: 1. 执行第 224 行 dist2bbox 公式解码
    CPU->>CPU: 2. Confidence Filter & xywh 转 xyxy
    CPU->>CPU: 3. CPU-side NMS 过滤 (max_det=300)
    CPU->>CPU: 4. Scale boxes back to original image
    CPU-->>Det: 返回最终 xyxy + score + class
```

## 为什么新方案更具有学术与工业严谨性？

代码段

```mermaid
flowchart TD
    A["新方案对比维度"] --> B["1. 结构完全对齐<br/>(Structure Alignment)"]
    A --> C["2. 算子运行环境<br/>(Operator Environment)"]
    A --> D["3. 核心变量聚焦<br/>(Core Variable Focus)"]

    B --> B1["两组模型 100% 共享 spacer_640_raw_pure.onnx"]
    B1 --> B2["消除因 ONNX 内部插入 Q/DQ 节点<br/>引发的黑盒图优化/算子代差扰动"]

    C --> C1["将 NPU 不擅长的非线性算子移出图结构"]
    C1 --> C2["NPU 仅运行高效率卷积，避开 CPU Fallback<br/>NPU 推理时间有望暴跌至 2~5 ms"]

    D --> D1["唯一控制变量：量化校准集的空间纯净度"]
    D1 --> D2["实验组：InlierQ 背景涂灰静态化 (114)<br/>对照组：原始复杂背景"]
    D2 --> D3["直接反映 InlierQ 消除范围膨胀、<br/>优化 Scale 边界的纯粹量化红利 (mAP)"]
```

## 预期评测表现与潜在风险提示

### 1. 预期表现

- **Inference Time（板端推理时间）：** 实验组与对照组将实现完美的**毫秒级对齐**。由于抛弃了图内后处理，板端推理吞吐量（FPS）将突破工业级极限（有望达到 100+ FPS）。
- **Accuracy（mAP@0.5:0.95）：** 在速度完全一致的前提下，实验组由于输入了经 `InlierQ` 算法空间提纯（无背景噪声干扰）的校准集，其 NPU 特征图统计出的 Scale 边界将更加紧凑，从而在最终的准度比拼中展现出纯粹由量化算法带来的精度红利。

### 2. 风险与规避策略

| **潜在风险 (Risk)**             | **对板端流程的影响 (Impact)**                                | **新方案规避策略 (Mitigation)**                              |
| ------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **反量化带来的 CPU 开销**       | `dequant_outputs` 可能会在 CPU 端引入轻微的反量化计算耗时。  | 确保在后处理解码循环前，直接通过一次性矩阵操作（Vectorized Operation）将输出的张量转换为 `float32`，避免在循环内部逐点反量化。 |
| **YOLO 变体特征图排布匹配失败** | 外部 CPU 解码函数对多尺度特征图无法正确解析，导致 `preds` 为 0 或框位置错乱。 | **严格执行 Phase B/D 预案：** 在编译前使用 `Netron` 详细核对 `spacer_640_raw_pure.onnx` 的最后一层输出形状，对齐 `anchors` 和 `strides` 映射，微调 `eval/rknn-infer-test.py` 第 224 行的 `dist2bbox` 边界。 |

### 💡 架构合理性评估结论

**该结构完全合理且高度严谨。** 它成功打破了之前实验中“后处理算子混在 ONNX 图内导致 NPU 频繁触发 CPU Fallback（导致高达 54~63 ms 延时）”的泥潭。通过将实验组与对照组的输出路径**统一锁定在最原始的卷积特征图（Raw Split）上**，你真正做到了在速度完全对齐（同等硬件条件）的严苛约束下，去孤立论证 `InlierQ` 空间提纯算法对硬件量化边界的实际优化能力。这非常符合工业落地与学术严谨对比的标准。