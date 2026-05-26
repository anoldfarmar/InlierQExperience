# Progress Log

## Session: 2026-05-26

### Phase A: 基于 InlierQ 的无监督空间提纯校准集生成

- **Status:** complete
- **Started:** 2026-05-26
- **Completed:** 2026-05-26
- Actions taken:
  - 阅读并理解 InlierQ 论文核心算法（梯度感知体积显著性得分 + EM 双成分高斯混合模型）
  - 阅读论文笔记 note_26_05.md，确认对激活值、检测头热力图、EM 聚类等概念的理解
  - 阅读原始 plan.md，梳理五阶段（A-E）工业极限加速版方案
  - 创建 task_plan.md、findings.md、progress.md 三个规划文件
  - 确定项目核心策略：在数据层面注入 InlierQ（校准图背景涂灰），绕过 RKNN 闭源工具链限制
  - 在 yolo26 环境中验证模型加载和梯度流动可行性
  - 实现 scripts/inlierq_purify.py：Hook 中间特征层(16/19/22) + cv3 类 logit 层
  - 修复关键 Bug：BCE loss 导致梯度方向反转（背景梯度 > 目标梯度），改用直接最大化 top-K logits
  - 实现 EM-GMM 双成分聚类（log-space + subsample 5w 加速）
  - 从 569 张训练图中随机选取 64 张，生成提纯校准集
- Results:
  - 64 张提纯校准图保存至 outputs/data/spacer_purified/
  - 平均背景涂灰率: 36.6%（range: 4.4% ~ 67.5%）
  - 检测保留率: 98.4%（63/64 detections preserved）
  - GMM 分离: Inlier mean=0.0015 (39.2%), Anomaly mean=0.00004 (60.8%)
- Key fixes:
  - Loss 函数从 BCE(pseudo-labels) 改为 -mean(topk_logits)，确保梯度仅在目标区域非零
  - GMM fit 前做 log-transform，改善小数值分布的数值稳定性
- Files created/modified:
  - scripts/inlierq_purify.py (created)
  - outputs/data/spacer_purified/ (65 files: 64 purified + 1 list)
  - task_plan.md (updated)
  - findings.md (updated)
  - progress.md (updated)

### Phase B: 剥离后处理的纯净 Raw ONNX 导出

- **Status:** complete
- **Started:** 2026-05-26
- **Completed:** 2026-05-26
- Actions taken:
  - 研究 YOLOv8 导出机制：分析 Detect head forward 方法，理解 end2end/export 模式
  - 创建 YOLOv8RawExport 包装器：跳过 Detect 后处理，仅运行 backbone+neck + cv2/cv3 分支
  - 导出 3 个 per-scale raw tensor：[bs, 5, 80, 80], [bs, 5, 40, 40], [bs, 5, 20, 20]
  - ONNX Runtime 验证：max_diff < 3.1e-5，PyTorch 输出与 ONNX 推理完全一致
- Results:
  - 产出：outputs/onnx/spacer_640_raw_pure.onnx (744.6 KB)
  - IR version: 10, Opset: 18
  - 输入：[bs, 3, 640, 640] images
  - 输出：output0 [bs, 5, 80, 80], output1 [bs, 5, 40, 40], output2 [bs, 5, 20, 20]
  - 无 Q/DQ 节点，纯 FP32，无 o2o/o2m/end2end 检测头后处理
  - 实验组与对照组 100% 共享此 ONNX 作为 RKNN 编译源头
- Files created/modified:
  - scripts/export_raw_onnx.py (created)
  - outputs/onnx/spacer_640_raw_pure.onnx (created)

### Phase C: RKNN 同配置全网纯 INT8 双路转换

- **Status:** complete
- **Started:** 2026-05-26
- **Completed:** 2026-05-26
- Actions taken:
  - 修复 ONNX 兼容性问题：降级 onnx 1.16.1（rknn-toolkit2 要求 onnx.mapping）、固定 batch=1 移除动态维度
  - 准备两组校准集：原始(64张 640×640) + InlierQ提纯(64张 640×640)
  - 编写 compile_rknn_dual.py：统一配置 → load_onnx → build(do_quantization=True) → export
  - C1 对照组编译完成：原始校准集 → spacer_raw_baseline_int8.rknn
  - C2 实验组编译完成：InlierQ提纯校准集 → spacer_raw_inlierq_purified_int8.rknn
- Results:
  - C1 Baseline: outputs/rknn/spacer_raw_baseline_int8.rknn (4174 KB, build 21s, 255层)
  - C2 InlierQ:  outputs/rknn/spacer_raw_inlierq_purified_int8.rknn (4174 KB, build 26s, 255层)
  - 两模型文件大小完全一致（4174 KB），仅校准数据集不同
  - 全网纯 INT8 量化（w8a8），输入输出均转为 int8 dtype
  - 共享同一 ONNX 源头：spacer_640_raw_pure.onnx (738 KB, opset 18, batch=1)
- Key fixes:
  - onnx 版本 downgrade 1.21→1.16.1 解决 onnx.mapping 兼容性
  - Phase B ONNX 重导出：移除 dynamic_axes，固定 batch=1
  - load_onnx 指定 input_size_list=[[1,3,640,640]]
- Files created/modified:
  - scripts/compile_rknn_dual.py (created)
  - scripts/export_raw_onnx.py (updated: 移除 dynamic_axes)
  - outputs/data/spacer_original_640/ (created: 64张resize原始图片)
  - outputs/rknn/spacer_raw_baseline_int8.rknn (created)
  - outputs/rknn/spacer_raw_inlierq_purified_int8.rknn (created)
  - outputs/rknn/dataset_baseline.txt (created)
  - outputs/rknn/dataset_inlierq.txt (created)

### Phase D: 评估脚本 Raw 路径适配

- **Status:** complete
- **Started:** 2026-05-26
- **Completed:** 2026-05-26
- Actions taken:
  - 复制 rknnquantizationLearning/eval/rknn-infer-test.py 到 InlierQExperience/eval/
  - 新增 prepare_raw_outputs() 函数：将 3-output per-scale [bs,5,H,W] 格式转置为 [bs,8400,5] 统一格式
  - 修复 dist2bbox 解码激活条件：output_format=="raw" 时强制解码，不依赖 boxes.max()<50 的启发式检测
  - 修复 sigmoid 数值溢出：对 score logits 做 clip(-50,50) 避免 np.exp(-scores) 上溢
  - 修复 numpy API 兼容：np.trapz → np.trapezoid（np>=2.0 移除了 trapz）
  - 新增 ONNXFallback 后端 + --onnx 参数：支持无 RK3588 板时本地 FP32 测试全流程
  - 创建 eval/run_comparison.py：一键运行 baseline vs InlierQ 双模型对比评测
  - ONNX 回退模式验证：77 张测试图全流程跑通（pre+infer+post+FPS+mAP），验证 decode/metrics 逻辑正确
- Results:
  - 3-output per-scale raw 格式的 decode 管线完全打通
  - dist2bbox 解码正确性通过单图可视化验证
  - NMS + mAP 计算 pipeline 就绪，等待板端真实 INT8 数据
- Key fixes:
  - prepare_raw_outputs: transpose [bs,5,H,W]→[bs,H,W,5]→reshape [bs,H*W,5] 确保 channel 维度在 axis=-1
  - output_format=="raw" 时强制 dist2bbox decode，绕过大值 logits 导致的 auto-detect 失败
  - sigmoid clip(-50,50) 避免溢出，保持数值稳定
- Files created/modified:
  - eval/rknn-infer-test.py (copied & adapted)
  - eval/run_comparison.py (created)

### Phase E: RK3588 工业极限加速版板端评测

- **Status:** pending
- Actions taken:
  -
- Files created/modified:
  -

## Test Results

| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
|      |       |          |        |        |

## Error Log

| Timestamp | Error | Attempt | Resolution |
|-----------|-------|---------|------------|
| 2026-05-26 | onnx 1.21 无 onnx.mapping → rknn load_onnx 崩溃 | 1 | downgrade onnx 到 1.16.1 |
| 2026-05-26 | ONNX 动态 batch 'batch' 不被 RKNN 支持 | 1 | Phase B 重导出：移除 dynamic_axes，固定 batch=1 |
| 2026-05-26 | load_onnx 指定 outputs 触发 crop 警告 | 1 | 移除 outputs 参数（模型已有正确输出节点） |
| 2026-05-26 | decode_yolo_output 无法处理 [bs,5,H,W] per-scale 格式，reshape 后 channel 维度错误 | 1 | 新增 prepare_raw_outputs(): transpose CHW→HWC 再 reshape |
| 2026-05-26 | dist2bbox auto-detect (boxes.max()<50) 因大值 logits 失败 | 1 | output_format=="raw" 时强制启用 dist2bbox 解码 |
| 2026-05-26 | sigmoid(np.exp(-scores)) 对极端负值上溢，置信度全部饱和为 1.0 | 1 | clip(-50, 50) 后做 sigmoid，数值稳定 |
| 2026-05-26 | numpy 2.x 已移除 np.trapz → AttributeError | 1 | 改用 np.trapezoid |

## 5-Question Reboot Check

| Question | Answer |
|----------|--------|
| Where am I? | Phase D 完成 → 即将进入 Phase E: 板端评测 |
| Where am I going? | Phase E: 连接 RK3588 板端，运行 run_comparison.py 对比双模型 |
| What's the goal? | RK3588 纯 INT8 量化 100+ FPS，利用 InlierQ 提纯校准集提升量化精度 |
| What have I learned? | Ph.A: BCE→-mean(topk)修复梯度反转; Ph.B: YOLOv8RawExport; Ph.C: onnx兼容+fixed batch; Ph.D: CHW→HWC transpose + dist2bbox强制解码 + sigmoid clip |
| What have I done? | Phase A ✓ (64张提纯校准图), Phase B ✓ (ONNX 738KB), Phase C ✓ (双路RKNN 4174KB), Phase D ✓ (eval脚本适配+ONNX验证)

---
*Update after completing each phase or encountering errors*
