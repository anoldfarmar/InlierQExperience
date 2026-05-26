import openpyxl
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill, numbers
from openpyxl.utils import get_column_letter

wb = openpyxl.Workbook()

# ===== Sheet 1: 综合对比总览 =====
ws = wb.active
ws.title = "性能对比总览"

# 样式定义
header_font = Font(name="Microsoft YaHei", bold=True, size=12, color="FFFFFF")
title_font = Font(name="Microsoft YaHei", bold=True, size=14)
section_font = Font(name="Microsoft YaHei", bold=True, size=11, color="1F4E79")
normal_font = Font(name="Microsoft YaHei", size=11)
highlight_font = Font(name="Microsoft YaHei", size=11, bold=True, color="C00000")
better_font = Font(name="Microsoft YaHei", size=11, bold=True, color="007A33")

header_fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
section_fill = PatternFill(start_color="D6E4F0", end_color="D6E4F0", fill_type="solid")
alt_fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
better_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
left_align = Alignment(horizontal="left", vertical="center", wrap_text=True)
thin_border = Border(
    left=Side(style="thin"), right=Side(style="thin"),
    top=Side(style="thin"), bottom=Side(style="thin")
)

# 列宽
ws.column_dimensions["A"].width = 6
ws.column_dimensions["B"].width = 28
ws.column_dimensions["C"].width = 30
ws.column_dimensions["D"].width = 30
ws.column_dimensions["E"].width = 18

# 标题行
ws.merge_cells("A1:E1")
ws["A1"] = "RK3588 模型性能对比: Baseline vs InlierQ (INT8)"
ws["A1"].font = title_font
ws["A1"].alignment = center_align
ws.row_dimensions[1].height = 30

ws.merge_cells("A2:E2")
ws["A2"] = "Backend: rknn_lite2 | Target: rk3588 | Images: 77"
ws["A2"].font = Font(name="Microsoft YaHei", size=10, color="555555")
ws["A2"].alignment = center_align

# 表头
row = 4
headers = ["序号", "指标", "Baseline\n(spacer_raw_baseline_int8)", "InlierQ\n(spacer_raw_inlierq_purified_int8)", "差异 (Δ)"]
for col, h in enumerate(headers, 1):
    cell = ws.cell(row=row, column=col, value=h)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = center_align
    cell.border = thin_border
ws.row_dimensions[row].height = 35

# ===== 准确度指标 =====
row = 5
ws.merge_cells(f"A{row}:E{row}")
ws.cell(row=row, column=1, value="准度指标 (Accuracy)").font = section_font
ws.cell(row=row, column=1).fill = section_fill
ws.cell(row=row, column=1).alignment = left_align
for c in range(1, 6):
    ws.cell(row=row, column=c).border = thin_border

accuracy_data = [
    ("1", "mAP@0.5", 0.9764, 0.9950),
    ("2", "mAP@0.5:0.95", 0.6549, 0.6514),
    ("3", "Precision", 0.9837, 0.9965),
    ("4", "Recall", 0.9861, 1.0000),
]

for i, (num, name, base, inlier) in enumerate(accuracy_data):
    row = 6 + i
    diff = inlier - base
    pct = (diff / base * 100) if base != 0 else 0
    diff_str = f"{diff:+.4f} ({pct:+.2f}%)"
    is_better_inlier = inlier > base
    is_better_base = base > inlier

    ws.cell(row=row, column=1, value=num).font = normal_font
    ws.cell(row=row, column=2, value=name).font = Font(name="Microsoft YaHei", bold=True, size=11)
    ws.cell(row=row, column=3, value=base).font = normal_font
    ws.cell(row=row, column=4, value=inlier).font = normal_font
    ws.cell(row=row, column=5, value=diff_str).font = normal_font

    for c in range(1, 6):
        ws.cell(row=row, column=c).alignment = center_align
        ws.cell(row=row, column=c).border = thin_border
        if i % 2 == 0:
            ws.cell(row=row, column=c).fill = alt_fill

    ws.cell(row=row, column=3).number_format = '0.0000'
    ws.cell(row=row, column=4).number_format = '0.0000'

    # 标记更优值
    if is_better_inlier and is_better_base:
        pass
    elif is_better_inlier:
        ws.cell(row=row, column=4).font = better_font
        ws.cell(row=row, column=4).fill = better_fill
    elif is_better_base:
        ws.cell(row=row, column=3).font = better_font
        ws.cell(row=row, column=3).fill = better_fill

# ===== 速度指标 =====
row = 11
ws.merge_cells(f"A{row}:E{row}")
ws.cell(row=row, column=1, value="速度指标 (Speed per image)").font = section_font
ws.cell(row=row, column=1).fill = section_fill
ws.cell(row=row, column=1).alignment = left_align
for c in range(1, 6):
    ws.cell(row=row, column=c).border = thin_border

speed_data = [
    ("5", "Pre-process (ms)", 3.34, 3.40),
    ("6", "Inference (ms)", 22.53, 23.42),
    ("7", "Post-process (ms)", 1.22, 1.34),
    ("8", "Total (ms)", 27.09, 28.16),
    ("9", "FPS", 36.91, 35.51),
]

for i, (num, name, base, inlier) in enumerate(speed_data):
    r = 12 + i
    diff = inlier - base
    pct = (diff / base * 100) if base != 0 else 0
    diff_str = f"{diff:+.2f} ({pct:+.2f}%)"
    is_better_base = name == "FPS"  # FPS: 越高越好
    is_better_inlier = inlier > base if is_better_base else inlier < base
    is_better_base_val = base > inlier if is_better_base else base < inlier

    ws.cell(row=r, column=1, value=num).font = normal_font
    ws.cell(row=r, column=2, value=name).font = Font(name="Microsoft YaHei", bold=True, size=11)
    ws.cell(row=r, column=3, value=base).font = normal_font
    ws.cell(row=r, column=4, value=inlier).font = normal_font
    ws.cell(row=r, column=5, value=diff_str).font = normal_font

    for c in range(1, 6):
        ws.cell(row=r, column=c).alignment = center_align
        ws.cell(row=r, column=c).border = thin_border
        if i % 2 == 0:
            ws.cell(row=r, column=c).fill = alt_fill

    ws.cell(row=r, column=3).number_format = '0.00'
    ws.cell(row=r, column=4).number_format = '0.00'

    # 标记更优值 (速度指标: 越小越好, FPS例外)
    if is_better_base_val:
        ws.cell(row=r, column=3).font = better_font
        ws.cell(row=r, column=3).fill = better_fill
    elif is_better_inlier:
        ws.cell(row=r, column=4).font = better_font
        ws.cell(row=r, column=4).fill = better_fill

# ===== 结论行 =====
row = 18
ws.merge_cells(f"A{row}:E{row}")
ws.cell(row=row, column=1, value="结论").font = section_font
ws.cell(row=row, column=1).fill = section_fill
ws.cell(row=row, column=1).alignment = left_align
for c in range(1, 6):
    ws.cell(row=row, column=c).border = thin_border

conclusions = [
    "Baseline 在 mAP@0.5:0.95 上略优 (+0.54%), 同时在速度上全面占优 (FPS: 36.91 vs 35.51)",
    "InlierQ 在 mAP@0.5 上大幅领先 (+1.90%), Precision (+1.30%), Recall 达到 100%",
    "综合来看: Baseline 速度更快, InlierQ 检测精度更高。根据应用场景权衡选择。",
]
for i, text in enumerate(conclusions):
    r = 19 + i
    ws.merge_cells(f"A{r}:E{r}")
    ws.cell(row=r, column=1, value=text).font = Font(name="Microsoft YaHei", size=10, color="333333")
    ws.cell(row=r, column=1).alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[r].height = 22

# ===== Sheet 2: 原始数据 =====
ws2 = wb.create_sheet("原始数据")

raw_data = [
    ["参数", "Baseline", "InlierQ"],
    ["模型路径", "spacer_raw_baseline_int8.rknn", "spacer_raw_inlierq_purified_int8.rknn"],
    ["Backend", "rknn_lite2", "rknn_lite2"],
    ["Target", "rk3588", "rk3588"],
    ["Images", 77, 77],
    ["mAP@0.5", 0.9764, 0.9950],
    ["mAP@0.5:0.95", 0.6549, 0.6514],
    ["Precision", 0.9837, 0.9965],
    ["Recall", 0.9861, 1.0000],
    ["Pre-process (ms)", 3.34, 3.40],
    ["Inference (ms)", 22.53, 23.42],
    ["Post-process (ms)", 1.22, 1.34],
    ["Total (ms)", 27.09, 28.16],
    ["FPS", 36.91, 35.51],
]

ws2.column_dimensions["A"].width = 22
ws2.column_dimensions["B"].width = 40
ws2.column_dimensions["C"].width = 40

for i, (a, b, c) in enumerate(raw_data):
    row = i + 1
    ws2.cell(row=row, column=1, value=a).font = Font(name="Microsoft YaHei", bold=(i == 0), size=11)
    ws2.cell(row=row, column=2, value=b).font = normal_font
    ws2.cell(row=row, column=3, value=c).font = normal_font
    for col in range(1, 4):
        ws2.cell(row=row, column=col).border = thin_border
        ws2.cell(row=row, column=col).alignment = center_align if col > 1 else left_align
    if i == 0:
        for col in range(1, 4):
            ws2.cell(row=row, column=col).fill = header_fill
            ws2.cell(row=row, column=col).font = header_font
    elif i % 2 == 0:
        for col in range(1, 4):
            ws2.cell(row=row, column=col).fill = alt_fill

# 保存
output_path = "//wsl.localhost/Ubuntu-22.04/home/paipaiqi01/workspace/InlierQExperience/eval/model_comparison.xlsx"
wb.save(output_path)
print(f"Saved to: {output_path}")
