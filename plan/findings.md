# Findings & Decisions

## Requirements

- 针对 RK3588 (Rock 5T) 硬件架构，实现纯 INT8 量化下的工业级推理加速（目标 100+ FPS）
- 利用 InlierQ 算法对校准数据集进行空间主动提纯，消除背景噪声对量化参数计算的干扰
- 剥离 YOLO 模型导出时的端到端检测头（o2o/o2m），将非线性排序算子交给 CPU 处理
- 实验组与对照组必须共享同一个 ONNX 文件，仅在校准集上体现 InlierQ 的差异
- 最终在板端完成精度（mAP）与吞吐量（FPS）的严格对比

## Research Findings

### InlierQ 论文核心发现

- **核心问题定义：** 目标检测中，背景杂乱和传感器噪声会产生大量任务无关的"异常值（Anomalies）"激活响应。这些异常值会显著扩大激活值的动态范围（Activation Range），扭曲分布，导致低比特量化时宝贵的量化分辨率被浪费在无用特征上
- **激活值定义：** 模型前向传播过程中，网络中所有层输出的特征图（Feature Maps）或张量（Tensors），即随着输入数据改变而动态计算出来的中间张量，涵盖 C×H×W 的特征图和 D 维特征向量
- **梯度感知体积显著性得分：** 利用目标检测头输出的预测热力图（Heatmap）计算梯度，通过 Top-K 高置信度区域定义辅助损失函数，计算每个空间体积的显著性得分。这确保评估反映的是"任务相关性"而非单纯的激活值大小
- **EM 算法分类：** 将显著性得分视为两成分概率混合模型，通过期望最大化（EM）算法进行无监督聚类，为每个体积拟合后验概率，明确区分 Inlier（留存物）和 Anomaly（异常值）
- **以留存物为中心的量化：** 量化算法在参数调整和范围选择时，显式丢弃异常值，只对留存物计算 Hessian 矩阵和优化量化误差

### InlierQ 关键特性

- **免标签（Label-free）：** 不需要真实标注，仅利用模型自身的检测头输出作为"伪标签"
- **极少样本：** 仅需 64 个无标注校准样本即可完成 PTQ
- **跨模态通用：** 相机（Camera）和激光雷达（LiDAR）均适用
- **实验效果：** W8A8 下与基线持平；W4A4 极限量化下 2D mAP@[0.5:0.95] 提升高达 0.4%，3D LiDAR 提升高达 3.2%

### 项目技术路线（"借鸡生蛋"策略）

- InlierQ 的核心洞察：既然 FP32 模型已经训练得很好，就直接用模型自己的预测结果（热力图高置信度 Top-K 区域）作为"伪标签"，实现无监督的 Inlier/Anomaly 分离
- 本项目的巧妙之处：由于 RKNN 工具链是闭源黑盒，无法直接修改内部的量化参数计算逻辑，因此将 InlierQ 的"知识"提前注入到校准图片中（通过背景涂灰/涂黑），使得 RKNN 编译器在统计激活值范围时，自动排除背景噪声的干扰 → Scale 参数自然收敛到更优值

## Technical Decisions

| Decision | Rationale |
|----------|-----------|
| 使用 114 灰色填充 Anomaly 区域 | 114 是 YOLO 常用数据集（如 COCO）的通道均值，填充后边界过渡更平滑 |
| 在数据层面注入 InlierQ 而非修改量化器 | RKNN 工具链闭源，无法干预内部量化参数计算；提纯校准图片是唯一可控的注入点 |
| 实验组与对照组共享同一 ONNX | 消除 ONNX 图结构差异带来的编译器融合策略代差，确保对比的公平性仅来自校准数据质量 |
| 剥离端到端检测头，输出 Raw 特征图 | NPU 不擅长排序/极大值筛选等非线性算子，交给 CPU 处理可大幅提升 FPS |

## Issues Encountered

| Issue | Resolution |
|-------|------------|
| BCE loss 导致梯度方向反转（背景 gradient > 目标 gradient），目标被错误涂灰 | 改用 `loss = -mean(topk_logits)` 直接最大化 top-K 置信度，使梯度仅在目标区域非零 |
| GMM 拟合 53.7w 样本慢且数值不稳定 | log-transform 改善小数值分布 + subsample 5w 加速拟合 |
| YOLOv8 默认导出含 end2end 后处理（decode + NMS），无法用于 Raw 对比 | 创建 YOLOv8RawExport 包装器，跳过 Detect._inference，仅输出 cv2/cv3 原始卷积结果 |
| rknn-toolkit2 2.3.2 不兼容 onnx>=1.17（onnx.mapping 移除） | downgrade onnx 到 1.16.1 |
| ONNX 动态 batch 维度（命名 'batch'）不被 RKNN 的 load_onnx 支持 | Phase B 重导出：移除 dynamic_axes，固定 batch=1；load_onnx 指定 input_size_list=[[1,3,640,640]] |
| load_onnx 指定 outputs 参数会触发不必要的 crop 路径 | 移除 outputs 参数，ONNX 模型已有正确的输出节点定义 |
| YOLOv8RawExport 输出 [bs,5,H,W] CHW 格式，decode 脚本期望 HWC 或 spatial 格式 | 新增 prepare_raw_outputs() 转置：CHW→HWC→reshape [bs, H*W, 5] |
| dist2bbox auto-detect 因 logits 范围过大失效 (boxes.max()>>50) | output_format=="raw" 强制启用 dist2bbox 解码 |
| sigmoid 对极端负 logit 上溢 → 所有置信度 = 1.0 | clip(-50,50) 保证数值稳定 |
| numpy 2.x 移除 np.trapz | 改用 np.trapezoid |

## Resources

- 论文：`paper/INLIER-CENTRIC POST-TRAINING QUANTIZATION.pdf`
- 论文笔记：`paper/note_26_05.md`
- 原始计划：`plan.md`
- Phase A 脚本：`scripts/inlierq_purify.py`
- Phase A 产出：`outputs/data/spacer_purified/`（64 张提纯校准图）
- Phase B 脚本：`scripts/export_raw_onnx.py`
- Phase B 产出：`outputs/onnx/spacer_640_raw_pure.onnx`（738 KB, 3 raw outputs, batch=1）
- Phase C 脚本：`scripts/compile_rknn_dual.py`
- Phase C 产出：`outputs/rknn/spacer_raw_baseline_int8.rknn` (4174 KB) + `spacer_raw_inlierq_purified_int8.rknn` (4174 KB)
- RKNN 评估脚本：`eval/rknn-infer-test.py`（已适配 3-output per-scale raw 格式，含 ONNX 回退模式）
- 对比评测脚本：`eval/run_comparison.py`（一键运行 baseline vs InlierQ 双模型评测）

## Visual/Browser Findings

- 论文 Figure 展示了 InlierQ 算法流程：逐层 Hook 记录激活值 → 检测头热力图计算显著性得分 → EM 聚类分离 Inlier/Anomaly → 仅对 Inlier 集合优化量化参数
- 论文中的激活值分布图显示，Anomaly 区域的激活响应会显著拉长分布的右尾，导致 MinMax 量化时将大量量化层级浪费在长尾噪声上

---
*Update this file after every 2 view/browser/search operations*
*This prevents visual information from being lost*
