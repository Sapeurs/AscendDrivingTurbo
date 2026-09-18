#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练日志解析工具
============================================================
从 mmengine 训练日志中提取每个 step 的 time、data_time 和 memory，
自动检测日志是单步打印还是 10 步打印（每条日志为 10 步平均值），
明细 sheet 保留全部步数，对比/统计/图表中剔除前 N 个训练步的预热数据，
对两个日志中相同步数计算 time / data_time 比值，生成 Excel 报表。
支持波动趋势分析和相关性分析。
自动生成 Markdown 对比报告（与 Excel 同目录、同名 _report.md）。

用法:
  python parse_training_log.py 1node.log 2node.log
  python parse_training_log.py 1node.log 2node.log -o result.xlsx
  python parse_training_log.py 1node.log 2node.log -max 100
  python parse_training_log.py 1node.log 2node.log -skip 20
  python parse_training_log.py 1node.log 2node.log --no-md
  python parse_training_log.py              # 交互式输入文件路径
  (也可将 .log 文件直接拖拽到脚本上运行)

参数:
  -o, --output PATH    指定输出 Excel 文件路径和名称
  -max N               统计训练步数上限（默认 0 不限制）
  -skip N              对比/统计/图表中剔除前 N 个训练步的预热数据（默认 10 步）
  --no-md              不自动生成 Markdown 报告
============================================================
"""

import argparse
import math
import os
import re
import sys
import subprocess

DEFAULT_SKIP_STEPS = 10


def _pause():
    if len(sys.argv) <= 1:
        try:
            input("按回车键退出...")
        except EOFError:
            pass


def ensure_openpyxl():
    try:
        import openpyxl
        return openpyxl
    except ImportError:
        print("[INFO] 首次运行，正在安装依赖库 openpyxl ...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "openpyxl"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except Exception:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "--user", "openpyxl"],
            )
        import openpyxl
        return openpyxl


STEP_RE = re.compile(
    r"Epoch\((?P<mode>\w+)\)\s*\[(?P<epoch>\d+)\]\[\s*(?P<step>\d+)/(?P<total>\d+)\]"
    r".*?\s+lr:\s*(?P<lr>[\d.eE+-]+)"
    r".*?\stime:\s*(?P<time>[\d.eE+-]+)"
    r"\s+data_time:\s*(?P<data_time>[\d.eE+-]+)"
    r"(?:\s+memory:\s*(?P<memory>[\d.eE+-]+))?"
    r"(?:.*?\s+loss:\s*(?P<loss>[\d.eE+-]+))?"
)
TS_RE = re.compile(r"(\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})")


def _detect_encoding(filepath):
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            with open(filepath, "r", encoding=enc) as f:
                f.read(4096)
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    return "utf-8"


def parse_log(filepath):
    encoding = _detect_encoding(filepath)
    records = []
    with open(filepath, "r", encoding=encoding, errors="replace") as f:
        for line in f:
            m = STEP_RE.search(line)
            if not m:
                continue
            ts_m = TS_RE.search(line)
            rec = {
                "step": int(m.group("step")),
                "epoch": int(m.group("epoch")),
                "mode": m.group("mode"),
                "total": int(m.group("total")),
                "lr": float(m.group("lr")),
                "time": float(m.group("time")),
                "data_time": float(m.group("data_time")),
                "memory": float(m.group("memory")) if m.group("memory") else None,
                "loss": float(m.group("loss")) if m.group("loss") else None,
                "timestamp": ts_m.group(1) if ts_m else "",
            }
            records.append(rec)
    return records


def _safe_div(a, b):
    if a is None or b is None or b == 0:
        return None
    return round(a / b, 4)


def _safe_avg(vals):
    return round(sum(vals) / len(vals), 4) if vals else None


def _safe_max(vals):
    return round(max(vals), 4) if vals else None


def _safe_min(vals):
    return round(min(vals), 4) if vals else None


def _safe_std(vals):
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    variance = sum((x - m) ** 2 for x in vals) / len(vals)
    return round(math.sqrt(variance), 4)


def _safe_cv(vals):
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    if m == 0:
        return 0.0
    return round(_safe_std(vals) / abs(m), 4)


def _pearson_corr(x_vals, y_vals):
    n = min(len(x_vals), len(y_vals))
    if n < 3:
        return None
    x, y = x_vals[:n], y_vals[:n]
    mx, my = sum(x) / n, sum(y) / n
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    dx = math.sqrt(sum((xi - mx) ** 2 for xi in x))
    dy = math.sqrt(sum((yi - my) ** 2 for yi in y))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def _classify_cv(cv):
    if cv < 0.05:
        return "平稳"
    elif cv < 0.15:
        return "轻微波动"
    elif cv < 0.30:
        return "中等波动"
    else:
        return "剧烈波动"


def _trend_desc(vals):
    if len(vals) < 4:
        return "数据不足"
    mid = len(vals) // 2
    first_half = vals[:mid]
    second_half = vals[mid:]
    avg1 = sum(first_half) / len(first_half)
    avg2 = sum(second_half) / len(second_half)
    if avg1 == 0:
        return "平稳" if avg2 == 0 else "上升"
    pct = (avg2 - avg1) / abs(avg1) * 100
    if pct > 5:
        return f"上升(+{pct:.1f}%)"
    elif pct < -5:
        return f"下降({pct:.1f}%)"
    else:
        return f"平稳({pct:+.1f}%)"


def _corr_desc(r):
    if r is None:
        return "数据不足"
    ar = abs(r)
    if ar < 0.3:
        strength = "弱"
    elif ar < 0.7:
        strength = "中等"
    else:
        strength = "强"
    direction = "正相关" if r > 0 else "负相关" if r < 0 else "无相关"
    return f"{strength}{direction}(r={r})"


def _detect_spikes(steps, vals, percentile=85, factor=1.5):
    """
    检测 spike（突刺）。阈值 = 前 percentile% 数据的平均值 × factor
    去掉最大的 (100-percentile)% 数据后计算均值，避免 spike 本身污染基准值
    返回: {
        "count": spike数量,
        "indices": spike的索引列表,
        "steps": spike对应的step列表,
        "values": spike对应的值列表,
        "threshold": 阈值,
        "is_periodic": 是否有周期性,
        "period": 周期（如果有的话）,
        "description": 描述文本
    }
    """
    if len(vals) < 5:
        return {"count": 0, "indices": [], "steps": [], "values": [],
                "threshold": None, "is_periodic": False, "period": None,
                "description": "数据不足"}

    sorted_vals = sorted(vals)
    n = len(sorted_vals)
    cut = int(n * percentile / 100)
    cut = max(cut, 1)
    base_vals = sorted_vals[:cut]
    base_mean = sum(base_vals) / len(base_vals)
    threshold = base_mean * factor

    spike_indices = [i for i, v in enumerate(vals) if v > threshold]
    spike_steps = [steps[i] for i in spike_indices]
    spike_values = [vals[i] for i in spike_indices]

    if len(spike_indices) < 2:
        desc = f"无spike (阈值={threshold:.2f})" if len(spike_indices) == 0 \
            else f"仅1个spike在step {spike_steps[0]} (阈值={threshold:.2f})"
        return {"count": len(spike_indices), "indices": spike_indices,
                "steps": spike_steps, "values": spike_values,
                "threshold": round(threshold, 4), "is_periodic": False,
                "period": None, "description": desc}

    intervals = [spike_indices[i+1] - spike_indices[i]
                 for i in range(len(spike_indices) - 1)]
    if intervals:
        from collections import Counter
        interval_counts = Counter(intervals)
        most_common_interval, most_common_count = interval_counts.most_common(1)[0]
        avg_interval = sum(intervals) / len(intervals)
        
        # 如果最常见的间隔占比超过 40%，则认为有周期性
        is_periodic = most_common_count >= len(intervals) * 0.4 and len(intervals) >= 3

        if is_periodic:
            desc = (f"{len(spike_indices)}个spike, 周期约{most_common_interval}步 "
                    f"(阈值={threshold:.2f})")
        else:
            desc = (f"{len(spike_indices)}个spike, 非周期性 "
                    f"(阈值={threshold:.2f})")
    else:
        desc = f"{len(spike_indices)}个spike (阈值={threshold:.2f})"
        is_periodic = False
        most_common_interval = None

    return {"count": len(spike_indices), "indices": spike_indices,
            "steps": spike_steps, "values": spike_values,
            "threshold": round(threshold, 4), "is_periodic": is_periodic,
            "period": most_common_interval,
            "description": desc}


def _detect_elevated_ranges(steps, vals, threshold_factor=1.5, min_length=3):
    """
    检测连续波动升高的区间。阈值 = mean + threshold_factor * std
    返回: {
        "ranges": [(start_step, end_step, peak_value, length), ...],
        "description": 描述文本
    }
    """
    if len(vals) < min_length:
        return {"ranges": [], "description": "数据不足"}

    mean = sum(vals) / len(vals)
    std = _safe_std(vals)
    threshold = mean + threshold_factor * std

    ranges = []
    in_range = False
    range_start = None
    range_peak = None
    range_length = 0

    for i, v in enumerate(vals):
        if v > threshold:
            if not in_range:
                in_range = True
                range_start = steps[i]
                range_peak = v
                range_length = 1
            else:
                range_length += 1
                if v > range_peak:
                    range_peak = v
        else:
            if in_range and range_length >= min_length:
                range_end = steps[i - 1]
                ranges.append((range_start, range_end,
                               round(range_peak, 4), range_length))
            in_range = False
            range_length = 0

    # 处理末尾的区间
    if in_range and range_length >= min_length:
        range_end = steps[-1]
        ranges.append((range_start, range_end,
                       round(range_peak, 4), range_length))

    if not ranges:
        desc = f"无连续升高区间 (阈值={threshold:.2f})"
    else:
        range_strs = [f"step {s}~{e}({l}步,峰值{p:.2f})"
                      for s, e, p, l in ranges[:5]]
        if len(ranges) > 5:
            range_strs.append(f"...共{len(ranges)}个")
        desc = f"{len(ranges)}个升高区间: {', '.join(range_strs)}"

    return {"ranges": ranges, "description": desc}


def _compute_fluctuation_analysis(comp_data, labels):
    analysis = {}
    for i, (label, recs) in enumerate(comp_data):
        if not recs:
            continue
        steps = [r["step"] for r in recs]
        times = [r["time"] for r in recs]
        data_times = [r["data_time"] * 100 for r in recs]
        mems = [r["memory"] for r in recs if r["memory"] is not None]
        mem_steps = [r["step"] for r in recs if r["memory"] is not None]

        analysis[label] = {
            "time": {
                "mean": _safe_avg(times),
                "std": _safe_std(times),
                "cv": _safe_cv(times),
                "min": _safe_min(times),
                "max": _safe_max(times),
                "trend": _trend_desc(times),
                "cv_class": _classify_cv(_safe_cv(times)),
                "spikes": _detect_spikes(steps, times),
                "elevated": _detect_elevated_ranges(steps, times),
            },
            "data_time": {
                "mean": _safe_avg(data_times),
                "std": _safe_std(data_times),
                "cv": _safe_cv(data_times),
                "min": _safe_min(data_times),
                "max": _safe_max(data_times),
                "trend": _trend_desc(data_times),
                "cv_class": _classify_cv(_safe_cv(data_times)),
                "spikes": _detect_spikes(steps, data_times),
                "elevated": _detect_elevated_ranges(steps, data_times),
            },
            "memory": {
                "mean": _safe_avg(mems) if mems else None,
                "std": _safe_std(mems) if mems else None,
                "cv": _safe_cv(mems) if mems else None,
                "min": _safe_min(mems) if mems else None,
                "max": _safe_max(mems) if mems else None,
                "trend": _trend_desc(mems) if mems else "无数据",
                "cv_class": _classify_cv(_safe_cv(mems)) if mems else "无数据",
                "spikes": _detect_spikes(mem_steps, mems) if mems else None,
                "elevated": _detect_elevated_ranges(mem_steps, mems) if mems else None,
            },
            "corr_time_dt": _pearson_corr(times, data_times),
            "corr_time_mem": _pearson_corr(
                times, [r["memory"] for r in recs]
            ) if any(r["memory"] is not None for r in recs) else None,
            "corr_dt_mem": _pearson_corr(
                data_times, [r["memory"] for r in recs]
            ) if any(r["memory"] is not None for r in recs) else None,
        }
    return analysis


def detect_stride(records):
    if len(records) < 2:
        return 1
    intervals = []
    for i in range(min(10, len(records) - 1)):
        d = records[i + 1]["step"] - records[i]["step"]
        if d > 0:
            intervals.append(d)
    if not intervals:
        return 1
    from collections import Counter
    most_common_val, most_common_count = Counter(intervals).most_common(1)[0]
    if most_common_val >= 5 and most_common_count >= len(intervals) * 0.5:
        return most_common_val
    return 1


def lines_for_steps(stride, max_step):
    if max_step <= 0:
        return 0
    if stride >= 5:
        return max_step // stride
    return max_step


def write_excel(file_data, output_path, skip_steps=0, max_step=0, stride=1, chart_max_steps=200):
    openpyxl = ensure_openpyxl()
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.chart import LineChart, Reference
    from openpyxl.chart.axis import NumericAxis
    from openpyxl.chart.series import SeriesLabel
    from openpyxl.utils import get_column_letter

    wb = Workbook()

    header_font = Font(name="微软雅黑", bold=True, color="FFFFFF", size=10)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    cell_font = Font(name="微软雅黑", size=10)
    center = Alignment(horizontal="center", vertical="center")
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    alt_fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
    ratio_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    highlight_fill_g = PatternFill(start_color="92D050", end_color="92D050", fill_type="solid")
    highlight_font_b = Font(name="微软雅黑", bold=True, size=10)
    section_fill = PatternFill(start_color="D6E4F0", end_color="D6E4F0", fill_type="solid")
    section_font = Font(name="微软雅黑", bold=True, size=10, color="1F4E79")

    def apply_header_style(ws, ncols):
        for c in range(1, ncols + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = center
            cell.border = border

    def apply_body_style(ws, nrows, ncols, start_row=2, ratio_cols=None):
        ratio_cols = ratio_cols or set()
        for r in range(start_row, nrows + start_row):
            for c in range(1, ncols + 1):
                cell = ws.cell(row=r, column=c)
                cell.font = cell_font
                cell.alignment = center
                cell.border = border
                if r % 2 == 0:
                    cell.fill = alt_fill
                if c in ratio_cols:
                    cell.fill = ratio_fill

    def set_col_widths(ws, widths):
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

    labels = [label for label, _ in file_data]
    has_ratio = len(labels) == 2

    skip_lines = (skip_steps + stride - 1) // stride if stride > 0 else skip_steps

    if max_step > 0:
        comp_data = [(label, [r for r in recs[skip_lines:] if r["step"] <= max_step])
                     for label, recs in file_data]
    else:
        comp_data = [(label, recs[skip_lines:]) for label, recs in file_data]

    step_maps = {}
    for label, recs in comp_data:
        step_maps[label] = {r["step"]: r for r in recs}

    all_steps = sorted(
        set().union(*(set(r["step"] for r in recs) for _, recs in comp_data))
    )
    if has_ratio:
        common_steps = sorted(set(step_maps[labels[0]]) & set(step_maps[labels[1]]))
    else:
        common_steps = []

    fluctuation = _compute_fluctuation_analysis(comp_data, labels)

    # ========================================================
    # Sheet 1: 对比 (含 memory + 比值)
    # ========================================================
    ws1 = wb.active
    ws1.title = "对比"

    headers = ["Step"]
    for label in labels:
        headers += [f"{label}_time", f"{label}_data_time(×100)", f"{label}_memory"]
    ratio_col_start = len(headers) + 1
    if has_ratio:
        headers += [
            f"time比值({labels[0]}/{labels[1]})",
            f"data_time比值({labels[0]}/{labels[1]})",
        ]
    ws1.append(headers)
    ncols = len(headers)

    for step in all_steps:
        row = [step]
        vals_t, vals_d = [], []
        for label in labels:
            rec = step_maps[label].get(step)
            if rec:
                row += [round(rec["time"], 4), round(rec["data_time"] * 100, 4),
                        rec["memory"]]
                vals_t.append(rec["time"])
                vals_d.append(rec["data_time"])
            else:
                row += [None, None, None]
                vals_t.append(None)
                vals_d.append(None)
        if has_ratio:
            row += [_safe_div(vals_t[0], vals_t[1]),
                    _safe_div(vals_d[0], vals_d[1])]
        ws1.append(row)

    nrows = len(all_steps)
    ratio_cols = set(range(ratio_col_start, ncols + 1)) if has_ratio else set()
    apply_header_style(ws1, ncols)
    apply_body_style(ws1, nrows, ncols, ratio_cols=ratio_cols)

    widths = [8] + [16, 18, 14] * len(labels)
    if has_ratio:
        widths += [24, 28]
    set_col_widths(ws1, widths)
    ws1.freeze_panes = "A2"
    for r in range(2, nrows + 2):
        for c in range(2, ncols + 1):
            ws1.cell(row=r, column=c).number_format = "0.0000"

    # ---- 趋势图 ----
    if nrows > 0:
        cats = Reference(ws1, min_col=1, min_row=2, max_row=nrows + 1)
        anchor_col = get_column_letter(ncols + 2)

        chart_t = LineChart()
        chart_t.title = "每步 time 对比"
        chart_t.style = 2
        chart_t.x_axis.title = "Step"
        chart_t.y_axis.title = "time (s)"
        chart_t.width = 26
        chart_t.height = 13
        chart_t.legend.position = "tr"  # 图例放在右上角
        for i, label in enumerate(labels):
            col = 2 + i * 3
            ref = Reference(ws1, min_col=col, min_row=1, max_col=col, max_row=nrows + 1)
            chart_t.add_data(ref, titles_from_data=True)
        chart_t.set_categories(cats)
        ws1.add_chart(chart_t, f"{anchor_col}2")

        chart_d = LineChart()
        chart_d.title = "每步 data_time 对比"
        chart_d.style = 3
        chart_d.x_axis.title = "Step"
        chart_d.y_axis.title = "data_time (s)"
        chart_d.width = 26
        chart_d.height = 13
        chart_d.legend.position = "tr"  # 图例放在右上角
        for i, label in enumerate(labels):
            col = 3 + i * 3
            ref = Reference(ws1, min_col=col, min_row=1, max_col=col, max_row=nrows + 1)
            chart_d.add_data(ref, titles_from_data=True)
        chart_d.set_categories(cats)
        ws1.add_chart(chart_d, f"{anchor_col}30")

        if has_ratio:
            chart_r = LineChart()
            chart_r.title = f"time 比值 ({labels[0]}/{labels[1]})"
            chart_r.style = 10
            chart_r.x_axis.title = "Step"
            chart_r.y_axis.title = "比值"
            chart_r.width = 26
            chart_r.height = 13
            chart_r.legend.position = "tr"  # 图例放在右上角
            ref = Reference(ws1, min_col=ratio_col_start, min_row=1,
                            max_col=ratio_col_start, max_row=nrows + 1)
            chart_r.add_data(ref, titles_from_data=True)
            chart_r.set_categories(cats)
            ws1.add_chart(chart_r, f"{anchor_col}58")

    # ---- 各文件综合趋势图 (time + data_time×100 + memory, 双Y轴) ----
    if nrows > 0:
        chart_steps = all_steps
        if chart_max_steps > 0:
            chart_steps = all_steps[:chart_max_steps]
        chart_nrows = len(chart_steps)

        chart_data_start_row = nrows + 4
        chart_data_col = ncols + 2

        for fi, label in enumerate(labels):
            col_base = chart_data_col + fi * 4
            ws1.cell(row=chart_data_start_row, column=col_base, value="Step")
            ws1.cell(row=chart_data_start_row, column=col_base + 1, value="time")
            ws1.cell(row=chart_data_start_row, column=col_base + 2, value="data_time×100")
            ws1.cell(row=chart_data_start_row, column=col_base + 3, value="memory")
            for j, step in enumerate(chart_steps):
                r = chart_data_start_row + 1 + j
                ws1.cell(row=r, column=col_base, value=step)
                rec = step_maps[label].get(step)
                if rec:
                    ws1.cell(row=r, column=col_base + 1, value=round(rec["time"], 4))
                    ws1.cell(row=r, column=col_base + 2, value=round(rec["data_time"] * 100, 4))
                    ws1.cell(row=r, column=col_base + 3, value=rec["memory"])

            chart_cats = Reference(ws1, min_col=col_base,
                                   min_row=chart_data_start_row + 1,
                                   max_row=chart_data_start_row + chart_nrows)

            chart_main = LineChart()
            chart_main.title = f"{label} - time / data_time×100 / memory 趋势"
            chart_main.style = 2
            chart_main.x_axis.title = "Step"
            chart_main.y_axis.title = "time / data_time×100 (s)"
            chart_main.width = 30
            chart_main.height = 15
            chart_main.legend.position = "tr"  # 图例放在右上角

            ref_t = Reference(ws1, min_col=col_base + 1,
                              min_row=chart_data_start_row,
                              max_row=chart_data_start_row + chart_nrows)
            ref_dt = Reference(ws1, min_col=col_base + 2,
                               min_row=chart_data_start_row,
                               max_row=chart_data_start_row + chart_nrows)
            chart_main.add_data(ref_t, titles_from_data=True)
            chart_main.add_data(ref_dt, titles_from_data=True)
            chart_main.set_categories(chart_cats)
            chart_main.series[0].graphicalProperties.line.width = 22000
            chart_main.series[1].graphicalProperties.line.width = 22000

            has_mem = any(step_maps[label].get(s, {}).get("memory") is not None
                          for s in chart_steps)
            if has_mem:
                chart_mem = LineChart()
                ref_mem = Reference(ws1, min_col=col_base + 3,
                                    min_row=chart_data_start_row,
                                    max_row=chart_data_start_row + chart_nrows)
                chart_mem.add_data(ref_mem, titles_from_data=True)
                chart_mem.set_categories(chart_cats)
                chart_mem.y_axis.title = "memory (MB)"
                chart_mem.y_axis.axId = 200
                chart_mem.y_axis.crosses = "max"
                chart_mem.series[0].graphicalProperties.line.width = 22000
                chart_main.y_axis.crosses = "min"
                chart_main += chart_mem

            chart_row = 84 + fi * 28
            ws1.add_chart(chart_main, f"{anchor_col}{chart_row}")

    # ========================================================
    # Sheet: 各文件明细
    # ========================================================
    for idx, (label, recs) in enumerate(file_data):
        ws = wb.create_sheet(title=label[:31])
        dheaders = ["Step", "Epoch", "Mode", "Timestamp",
                     "LR", "Time", "Data_Time", "Memory", "Loss"]
        ws.append(dheaders)
        for r in recs:
            ws.append([
                r["step"], r["epoch"], r["mode"], r["timestamp"],
                r["lr"], round(r["time"], 4), round(r["data_time"], 4),
                r["memory"], r["loss"],
            ])
        dnrows = len(recs)
        apply_header_style(ws, len(dheaders))
        apply_body_style(ws, dnrows, len(dheaders))
        set_col_widths(ws, [8, 8, 8, 18, 16, 12, 14, 10, 10])
        ws.freeze_panes = "A2"
        for r in range(2, dnrows + 2):
            ws.cell(row=r, column=5).number_format = "0.00E+00"
            ws.cell(row=r, column=6).number_format = "0.0000"
            ws.cell(row=r, column=7).number_format = "0.0000"

    # ========================================================
    # Sheet: 汇总统计 + 波动分析
    # ========================================================
    ws_s = wb.create_sheet(title="汇总统计")
    sheaders = ["指标"] + labels
    ws_s.append(sheaders)

    times_by_file = [[r["time"] for r in recs] for _, recs in comp_data]
    dts_by_file = [[r["data_time"] for r in recs] for _, recs in comp_data]
    mems_by_file = [[r["memory"] for r in recs if r["memory"] is not None]
                    for _, recs in comp_data]

    summary = [
        ("日志条数(含预热)", [len(recs) for _, recs in file_data]),
        ("日志条数(去预热)", [len(recs) for _, recs in comp_data]),
        ("训练步数(含预热)", [len(recs) * stride for _, recs in file_data]),
        ("训练步数(去预热)", [len(recs) * stride for _, recs in comp_data]),
        ("打印步幅", [stride if recs else None for _, recs in comp_data]),
        ("总训练步数 (iter)", [recs[0]["total"] if recs else None for _, recs in comp_data]),
        ("训练步范围(去预热)", [f"{recs[0]['step']}~{recs[-1]['step']}" if recs else None
                    for _, recs in comp_data]),
        ("平均 time (s)", [_safe_avg(t) for t in times_by_file]),
        ("最大 time (s)", [_safe_max(t) for t in times_by_file]),
        ("最小 time (s)", [_safe_min(t) for t in times_by_file]),
        ("平均 data_time (s)", [_safe_avg(d) for d in dts_by_file]),
        ("最大 data_time (s)", [_safe_max(d) for d in dts_by_file]),
        ("最小 data_time (s)", [_safe_min(d) for d in dts_by_file]),
        ("平均 memory (MB)", [_safe_avg(m) if m else None for m in mems_by_file]),
        ("最大 memory (MB)", [_safe_max(m) if m else None for m in mems_by_file]),
        ("最小 memory (MB)", [_safe_min(m) if m else None for m in mems_by_file]),
        ("注: 对比Sheet和波动分析中data_time已×100", [None] * len(labels)),
    ]

    if has_ratio:
        t_ratios = [
            step_maps[labels[0]][s]["time"] / step_maps[labels[1]][s]["time"]
            for s in common_steps
            if step_maps[labels[1]][s]["time"] != 0
        ]
        d_ratios = [
            step_maps[labels[0]][s]["data_time"] / step_maps[labels[1]][s]["data_time"]
            for s in common_steps
            if step_maps[labels[1]][s]["data_time"] != 0
        ]
        summary.append(("─" * 20, [None] * len(labels)))
        summary.append(("相同步数(去预热)", [len(common_steps), len(common_steps)]))
        summary.append((
            f"平均 time 比值 ({labels[0]}/{labels[1]})",
            [_safe_avg(t_ratios), _safe_avg(t_ratios)],
        ))
        summary.append((
            f"平均 data_time 比值 ({labels[0]}/{labels[1]})",
            [_safe_avg(d_ratios), _safe_avg(d_ratios)],
        ))

    highlight_names = {"平均 time (s)", "平均 data_time (s)"}

    for name, vals in summary:
        ws_s.append([name] + vals)

    summary_row_count = len(summary)
    apply_header_style(ws_s, len(sheaders))
    apply_body_style(ws_s, summary_row_count, len(sheaders))
    set_col_widths(ws_s, [28] + [20] * len(labels))
    ws_s.freeze_panes = "A2"
    for i, (name, _) in enumerate(summary):
        r = i + 2
        if name in highlight_names:
            for c in range(1, len(sheaders) + 1):
                ws_s.cell(row=r, column=c).fill = highlight_fill_g
                ws_s.cell(row=r, column=c).font = highlight_font_b
        for c in range(2, len(sheaders) + 1):
            val = ws_s.cell(row=r, column=c).value
            if isinstance(val, (int, float)):
                ws_s.cell(row=r, column=c).number_format = "0.0000"

    # ---- Spike 分析 ----
    gap_row = summary_row_count + 3
    fa_row = gap_row
    metric_names = {"time": "time (s)", "data_time": "data_time×100 (s)", "memory": "memory (MB)"}
    ws_s.cell(row=fa_row, column=1, value="Spike 分析 (突刺检测)")
    ws_s.cell(row=fa_row, column=1).font = Font(name="微软雅黑", bold=True, size=12, color="1F4E79")
    fa_row += 1

    spike_headers = ["文件", "指标", "Spike 描述"]
    for c, h in enumerate(spike_headers, 1):
        cell = ws_s.cell(row=fa_row, column=c)
        cell.value = h
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = border
    fa_row += 1

    for label in labels:
        if label not in fluctuation:
            continue
        fa = fluctuation[label]
        for mk in ["time", "data_time", "memory"]:
            info = fa[mk]
            if info["mean"] is None:
                continue
            spikes = info.get("spikes")
            if spikes is None:
                continue
            row_data = [label, metric_names[mk], spikes["description"]]
            for c, val in enumerate(row_data, 1):
                cell = ws_s.cell(row=fa_row, column=c)
                cell.value = val
                cell.font = cell_font
                cell.alignment = center
                cell.border = border
                if fa_row % 2 == 0:
                    cell.fill = alt_fill
            fa_row += 1

    wb.save(output_path)
    return fluctuation


def generate_md_report(excel_path, skip_steps=DEFAULT_SKIP_STEPS, max_step=0, stride=1):
    """从已生成的 Excel 报表中读取数据，自动生成 Markdown 对比报告。
    报告与 Excel 同目录、同名 (.md)。"""
    try:
        from openpyxl import load_workbook
    except ImportError:
        print("  [MD报告] openpyxl 不可用，跳过 MD 报告生成")
        return None

    from datetime import datetime

    wb = load_workbook(excel_path, data_only=True)
    sheet_names = wb.sheetnames

    # ---- 读取「汇总统计」sheet ----
    ws_s = wb["汇总统计"]
    summary_data = {}
    for row in ws_s.iter_rows(min_row=2, values_only=True):
        if row[0] and isinstance(row[0], str) and not row[0].startswith("─"):
            summary_data[row[0]] = list(row[1:])

    labels = []
    for cell in ws_s[1]:
        if cell.value and cell.value != "指标":
            labels.append(cell.value)

    has_ratio = len(labels) == 2

    # ---- 读取「对比」sheet ----
    ws_c = wb["对比"]
    compare_rows = []
    compare_headers = [cell.value for cell in ws_c[1]]
    for row in ws_c.iter_rows(min_row=2, values_only=True):
        if row[0] is not None:
            compare_rows.append(list(row))

    # ---- 从汇总中提取核心指标 ----
    def _get(key, idx=0):
        vals = summary_data.get(key, [])
        if idx < len(vals) and vals[idx] is not None:
            return vals[idx]
        return None

    def _fmt(val, suffix="", fmt=".4f"):
        if val is None:
            return "N/A"
        if isinstance(val, float):
            # 对 MB 值取整
            if "MB" in suffix:
                return f"{val:.0f}{suffix}"
            return f"{val:{fmt}}{suffix}"
        return f"{val}{suffix}"

    # ---- 确定报告路径 ----
    md_path = os.path.splitext(excel_path)[0] + "_report.md"
    if os.path.exists(md_path):
        # 避免覆盖已有报告（如果同名Excel和报告都存在）
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        md_path = os.path.splitext(excel_path)[0] + f"_report_{ts}.md"

    # ---- 构建报告内容 ----
    lines = []

    # 标题 + 元信息
    lines.append("# 训练日志 Step 数据对比报告")
    lines.append("")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"> 生成时间: {now_str}")

    # 对比范围描述
    step_start = _get("训练步范围(去预热)", 0)
    if step_start is None:
        step_range_desc = "去预热后"
    else:
        step_range_desc = f"去预热后 step {step_start}"
    if max_step > 0:
        range_text = f"前 {max_step} 步（{step_range_desc}）"
    elif step_start is not None:
        range_text = f"step {step_start}（跳过前 {skip_steps} 步预热）"
    else:
        range_text = f"跳过前 {skip_steps} 步预热"
    lines.append(f"> 对比范围: {range_text}")
    lines.append(f"> 日志目录: `{os.path.dirname(os.path.abspath(excel_path))}`")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ---- 1. 日志概要 ----
    lines.append("## 1. 日志概要")
    lines.append("")
    if labels:
        header = "| 项目 |" + "|".join(f" 日志 {i+1} " for i in range(len(labels))) + "|"
        lines.append(header)
        lines.append("|" + "|".join(["------"] * (len(labels) + 1)) + "|")

        info_rows = [
            ("文件名", lambda i: f"`{labels[i]}`"),
            ("日志条数（含预热）", lambda i: _get("日志条数(含预热)", i)),
            ("日志条数（去预热）", lambda i: _get("日志条数(去预热)", i)),
            ("训练步数范围", lambda i: _get("训练步范围(去预热)", i)),
            ("打印步幅", lambda i: _get("打印步幅", i)),
            ("总训练步数", lambda i: _get("总训练步数 (iter)", i)),
        ]
        for row_name, val_fn in info_rows:
            cells = [row_name]
            for i in range(len(labels)):
                v = val_fn(i)
                cells.append(str(v) if v is not None else "N/A")
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ---- 2. 核心指标对比 ----
    lines.append("## 2. ★ 核心指标对比")
    lines.append("")

    if labels:
        avg_t = [_get("平均 time (s)", i) for i in range(len(labels))]
        max_t = [_get("最大 time (s)", i) for i in range(len(labels))]
        min_t = [_get("最小 time (s)", i) for i in range(len(labels))]
        avg_dt = [_get("平均 data_time (s)", i) for i in range(len(labels))]
        max_dt = [_get("最大 data_time (s)", i) for i in range(len(labels))]
        avg_mem = [_get("平均 memory (MB)", i) for i in range(len(labels))]

        header = "| 指标 |" + "|".join(f" 日志 {i+1} " for i in range(len(labels)))
        if has_ratio:
            header += "| 差异 | 评价 |"
        else:
            header += "|"
        lines.append(header)
        sep = "|" + "|".join(["------"] * (len(labels) + 1))
        if has_ratio:
            sep += "|------|------|"
        else:
            sep += "|"
        lines.append(sep)

        def _diff_desc(v0, v1):
            if v0 is None or v1 is None:
                return "—", "—"
            diff = v1 - v0
            if v0 != 0:
                pct = diff / v0 * 100
                diff_str = f"+{diff:.4f}s ({pct:+.1f}%)" if diff >= 0 else f"{diff:.4f}s ({pct:.1f}%)"
            else:
                diff_str = f"{diff:+.4f}s"
            if has_ratio:
                if diff > 0:
                    eval_str = "日志2 慢于日志1" if len(labels) == 2 else "日志1 更快"
                elif diff < 0:
                    eval_str = "日志1 慢于日志2" if len(labels) == 2 else "日志1 更慢"
                else:
                    eval_str = "持平"
            else:
                eval_str = "—"
            return diff_str, eval_str

        def _mem_diff_desc(v0, v1):
            if v0 is None or v1 is None:
                return "—"
            diff = v1 - v0
            if abs(diff) < 1:
                return "显存占用基本一致"
            return f"{diff:+.0f} MB"

        # 平均 time
        diff_t, eval_t = _diff_desc(avg_t[0] if avg_t else None, avg_t[1] if len(avg_t) > 1 else None)
        row = f"| **平均 time** |" + "|".join(f" {_fmt(v, 's')} " for v in avg_t)
        if has_ratio:
            row += f"| {diff_t} | {eval_t} |"
        else:
            row += "|"
        lines.append(row)

        # 最大/最小 time
        lines.append(f"| 最大 time |" + "|".join(f" {_fmt(v, 's')} " for v in max_t) + "| — | — |" if has_ratio else "|")
        lines.append(f"| 最小 time |" + "|".join(f" {_fmt(v, 's')} " for v in min_t) + "| — | — |" if has_ratio else "|")

        # 平均 data_time
        dt_note = "data_time 占比均 <1%，无瓶颈" if all(
            (v is not None and v < 0.05) for v in avg_dt
        ) else ""
        diff_dt = f"{avg_dt[1] - avg_dt[0]:+.4f}s" if len(avg_dt) > 1 and avg_dt[0] is not None and avg_dt[1] is not None else "—"
        row = f"| **平均 data_time** |" + "|".join(f" {_fmt(v, 's')} " for v in avg_dt)
        if has_ratio:
            row += f"| {diff_dt} | {dt_note} |"
        else:
            row += "|"
        lines.append(row)
        lines.append(f"| 最大 data_time |" + "|".join(f" {_fmt(v, 's')} " for v in max_dt) + "| — | — |" if has_ratio else "|")

        # 平均 memory
        mem_diff = _mem_diff_desc(avg_mem[0] if avg_mem else None, avg_mem[1] if len(avg_mem) > 1 else None)
        row = f"| **平均 memory** |" + "|".join(f" {_fmt(v, ' MB')} " for v in avg_mem)
        if has_ratio:
            row += f"| {mem_diff} | — |"
        else:
            row += "|"
        lines.append(row)

    lines.append("")
    lines.append("---")
    lines.append("")

    # ---- 3. 逐步对比明细 ----
    lines.append("## 3. 逐步对比明细")
    lines.append("")

    if compare_rows and has_ratio:
        # 找到 time 列的索引
        t_cols = []
        for label in labels:
            for i, h in enumerate(compare_headers):
                if h and f"{label}_time" in str(h):
                    t_cols.append(i)
                    break

        ratio_col_idx = None
        for i, h in enumerate(compare_headers):
            if h and "time比值" in str(h):
                ratio_col_idx = i
                break

        if t_cols and len(t_cols) == 2:
            header = f"| Step | {labels[0]} time(s) | {labels[1]} time(s) | 比值 | 差异 |"
            lines.append(header)
            lines.append("|------|" + "----:|" * 2 + "-----:|------:|")

            for row in compare_rows:
                step = row[0]
                v0 = row[t_cols[0]] if t_cols[0] < len(row) else None
                v1 = row[t_cols[1]] if t_cols[1] < len(row) else None
                ratio = row[ratio_col_idx] if ratio_col_idx is not None and ratio_col_idx < len(row) else None

                if v0 is not None and v1 is not None:
                    diff = v1 - v0
                    diff_str = f"{diff:+.4f}"
                    # 标记 spike
                    if ratio is not None and isinstance(ratio, (int, float)):
                        if ratio < 0.7 or ratio > 1.4:
                            diff_str += " ⚠️"
                else:
                    diff_str = "—"

                v0_str = f"{v0:.4f}" if v0 is not None else "N/A"
                v1_str = f"{v1:.4f}" if v1 is not None else "N/A"
                ratio_str = f"{ratio:.4f}" if ratio is not None else "N/A"

                lines.append(f"| {step} | {v0_str} | {v1_str} | {ratio_str} | {diff_str} |")

    elif compare_rows:
        # 单文件或多文件（无比值）
        t_col_indices = []
        for label in labels:
            for i, h in enumerate(compare_headers):
                if h and f"{label}_time" in str(h):
                    t_col_indices.append(i)
                    break
        header = "| Step |" + "|".join(f" {labels[i]} time(s) " for i in range(len(labels))) + "|"
        lines.append(header)
        lines.append("|------|" + "----:|" * len(labels))

        for row in compare_rows:
            step = row[0]
            vals = []
            for idx in t_col_indices:
                v = row[idx] if idx < len(row) else None
                vals.append(f"{v:.4f}" if v is not None else "N/A")
            lines.append(f"| {step} |" + "|".join(f" {v} " for v in vals) + "|")

    lines.append("")
    lines.append("---")
    lines.append("")

    # ---- 4. 波动分析（Spike 检测）----
    lines.append("## 4. 波动分析（Spike 检测）")
    lines.append("")

    # 从汇总统计 sheet 中读取 spike 分析部分
    # spike 分析在 summary 之后，格式为: 文件 | 指标 | Spike 描述
    spike_found = False
    for row in ws_s.iter_rows(values_only=True):
        if row[0] and "Spike 分析" in str(row[0]):
            spike_found = True
            continue
        if spike_found:
            if row[0] and str(row[0]) == "文件":
                continue  # skip header
            if row[0] is not None and row[0] != "":
                file_label = row[0]
                metric = row[1] if len(row) > 1 else ""
                desc = row[2] if len(row) > 2 else ""
                lines.append(f"- **{file_label}** / {metric}: {desc}")
    lines.append("")

    # 补充 trend 和 cv 信息
    if labels:
        lines.append("### 趋势与稳定性")
        lines.append("")
        for i, label in enumerate(labels):
            fa = _get_fluctuation_for_label(labels, summary_data, i)
            lines.append(f"- {label}: {_fmt(avg_t[i] if i < len(avg_t) else None, 's')} 均值")
        lines.append("")

    lines.append("---")
    lines.append("")

    # ---- 5. 结论 ----
    lines.append("## 5. 结论")
    lines.append("")

    conclusions = []
    if has_ratio and len(avg_t) >= 2 and avg_t[0] is not None and avg_t[1] is not None:
        diff_pct = (avg_t[1] - avg_t[0]) / avg_t[0] * 100 if avg_t[0] != 0 else 0
        if diff_pct > 5:
            conclusions.append(
                f"**日志 1 性能优于日志 2**：平均 step time "
                f"{_fmt(avg_t[0], 's')} vs {_fmt(avg_t[1], 's')}，差异 {abs(diff_pct):.1f}%"
            )
        elif diff_pct < -5:
            conclusions.append(
                f"**日志 2 性能优于日志 1**：平均 step time "
                f"{_fmt(avg_t[1], 's')} vs {_fmt(avg_t[0], 's')}，差异 {abs(diff_pct):.1f}%"
            )
        else:
            conclusions.append(
                f"**两者性能接近**：平均 step time "
                f"{_fmt(avg_t[0], 's')} vs {_fmt(avg_t[1], 's')}，差异 {abs(diff_pct):.1f}%"
            )

    # data_time 结论
    if avg_dt and all((v is not None) for v in avg_dt):
        if all(v < 0.05 for v in avg_dt):
            conclusions.append(
                f"**data_time 无瓶颈**：两者 data_time 均在 ~{_fmt(avg_dt[0], 's')} 左右，"
                f"占 step time 比例 <1%"
            )

    # memory 结论
    if avg_mem[0] is not None and (len(avg_mem) < 2 or avg_mem[1] is not None):
        if len(avg_mem) >= 2:
            mem_diff = abs(avg_mem[0] - avg_mem[1])
            if mem_diff < 500:
                conclusions.append(
                    f"**显存占用一致**：两者均在 ~{_fmt(avg_mem[0], ' MB')}，无显著差异"
                )
            else:
                conclusions.append(
                    f"**显存有差异**：日志1 {_fmt(avg_mem[0], ' MB')} vs "
                    f"日志2 {_fmt(avg_mem[1], ' MB')}"
                )

    for i, c in enumerate(conclusions, 1):
        lines.append(f"{i}. {c}")

    lines.append("")

    # 建议
    suggestions = []
    if has_ratio and avg_t[0] is not None and avg_t[1] is not None:
        diff_pct = (avg_t[1] - avg_t[0]) / avg_t[0] * 100 if avg_t[0] != 0 else 0
        if abs(diff_pct) > 10:
            slower = "日志2" if diff_pct > 0 else "日志1"
            suggestions.append(f"- 排查{slower}的性能瓶颈原因（可能是系统级干扰或配置差异）")
            faster = "日志1" if diff_pct > 0 else "日志2"
            suggestions.append(f"- 如果需要稳定性能，建议参考{faster}的配置")
    if avg_dt and all((v is not None and v < 0.05) for v in avg_dt):
        suggestions.append("- 两份日志的 data_time 均很低，无需优化数据加载")

    if suggestions:
        lines.append("### 建议")
        lines.append("")
        for s in suggestions:
            lines.append(s)
        lines.append("")

    lines.append("---")
    lines.append("")

    # ---- 6. 数据文件 ----
    lines.append("## 6. 数据文件")
    lines.append("")
    lines.append(f"- Excel 对比报表: `{os.path.basename(excel_path)}`")
    lines.append(f"- 本报告: `{os.path.basename(md_path)}`")
    lines.append("")

    wb.close()

    # ---- 写入文件 ----
    content = "\n".join(lines)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(content)

    return md_path


def _get_fluctuation_for_label(labels, summary_data, idx):
    """辅助函数：从汇总数据中提取特定日志的信息"""
    return {"label": labels[idx]}


def print_fluctuation_analysis(fluctuation, labels):
    metric_names = {"time": "time (s)", "data_time": "data_time×100 (s)", "memory": "memory (MB)"}

    print(f"\n  {'=' * 70}")
    print("  Spike 分析 (突刺检测)")
    print(f"  {'=' * 70}")

    for label in labels:
        if label not in fluctuation:
            continue
        fa = fluctuation[label]
        short_label = label if len(label) <= 30 else "..." + label[-27:]
        print(f"\n  [{short_label}]")
        for mk in ["time", "data_time", "memory"]:
            info = fa[mk]
            if info["mean"] is None:
                continue
            spikes = info.get("spikes")
            if spikes is None:
                continue
            mn = metric_names[mk]
            print(f"    {mn:<18} {spikes['description']}")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="解析 mmengine 训练日志，提取每步 time/data_time/memory 生成 Excel 报表",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("inputs", nargs="*", help="日志文件路径（可拖拽传入）")
    parser.add_argument("-o", "--output", default=None,
                        help="输出 Excel 文件路径（默认: 日志同目录下 training_time_analysis.xlsx）")
    parser.add_argument("-max", type=int, default=0,
                        help="统计训练步数上限（默认 0 不限制；设为 100 则只统计去预热~第100步）")
    parser.add_argument("-skip", type=int, default=DEFAULT_SKIP_STEPS,
                        help=f"对比/统计中剔除前 N 个训练步的预热（默认 {DEFAULT_SKIP_STEPS} 步，"
                             f"自动换算跳过的日志条数）")
    parser.add_argument("-chart", type=int, default=200,
                        help="综合趋势图最大步数（默认 200 步）")
    parser.add_argument("--no-md", action="store_true",
                        help="不自动生成 Markdown 报告（默认会生成）")
    args = parser.parse_args()

    max_step = args.max
    skip_steps = args.skip
    chart_max_steps = args.chart
    print("=" * 56)
    print("        训练日志解析工具 (mmengine)")
    print(f"        [对比剔除前 {skip_steps} 步预热 | 明细保留全部]")
    print("=" * 56)

    files = args.inputs
    custom_output = args.output
    if not files:
        print("请输入日志文件路径（直接回车可使用默认文件名）:")
        files = []
        for i, hint in enumerate(["1node.log", "2node.log"], 1):
            raw = input(f"  文件{i} [{hint}]: ").strip().strip('"').strip("'")
            files.append(raw if raw else hint)
        if not custom_output:
            default_out = os.path.join(
                os.path.dirname(os.path.abspath(files[0])) if os.path.exists(files[0]) else ".",
                "training_time_analysis.xlsx",
            )
            raw_out = input(f"  输出Excel [{default_out}]: ").strip().strip('"').strip("'")
            if raw_out:
                custom_output = raw_out
        print()

    valid_files = []
    for f in files:
        if os.path.exists(f):
            valid_files.append(f)
        else:
            print(f"  [警告] 文件不存在，已跳过: {f}")

    if not valid_files:
        print("[错误] 没有有效的输入文件，程序退出。")
        _pause()
        return 1

    file_data = []
    for f in valid_files:
        label = os.path.splitext(os.path.basename(f))[0]
        print(f"  解析中: {f}")
        recs = parse_log(f)
        print(f"    -> 提取到 {len(recs)} 条 step 记录")
        if recs:
            print(f"    -> Epoch {recs[0]['epoch']}, 总步数 {recs[0]['total']}, "
                  f"步范围 {recs[0]['step']}~{recs[-1]['step']}")
        file_data.append((label, recs))

    strides = {}
    for label, recs in file_data:
        s = detect_stride(recs)
        strides[label] = s
        stride_desc = "单步打印" if s == 1 else f"{s}步打印（每条日志为{s}步的平均值）"
        print(f"  [自动检测] {label}: {stride_desc}")

    primary_label = file_data[0][0] if file_data else None
    stride = strides.get(primary_label, 1) if primary_label else 1

    skip_lines = (skip_steps + stride - 1) // stride if stride > 0 else skip_steps
    max_lines = lines_for_steps(stride, max_step)

    for label, recs in file_data:
        if len(recs) <= skip_lines:
            print(f"\n[错误] {label} 仅有 {len(recs)} 条日志，"
                  f"不足跳过前 {skip_lines} 条预热日志（{skip_steps} 步），程序终止。")
            _pause()
            return 1

    print(f"\n  [对比/统计中剔除前 {skip_steps} 步（{skip_lines} 条日志）预热，"
          f"明细 sheet 保留全部数据]")
    if max_step > 0:
        print(f"  [统计上限] 只统计训练步 <= {max_step} 的数据（共需 {max_lines} 条日志）")
    for label, recs in file_data:
        n_total = len(recs)
        if max_step > 0:
            comp_recs = [r for r in recs[skip_lines:] if r["step"] <= max_step]
        else:
            comp_recs = recs[skip_lines:]
        n_comp = len(comp_recs)
        step_end = comp_recs[-1]['step'] if comp_recs else "N/A"
        step_start = comp_recs[0]['step'] if comp_recs else "N/A"
        print(f"    {label}: 总 {n_total} 条日志，对比用 {n_comp} 条 "
              f"(训练步 {step_start}~{step_end})")

    if len(file_data) == 2:
        if max_step > 0:
            sm0 = {r["step"] for r in file_data[0][1][skip_lines:] if r["step"] <= max_step}
            sm1 = {r["step"] for r in file_data[1][1][skip_lines:] if r["step"] <= max_step}
        else:
            sm0 = {r["step"] for r in file_data[0][1][skip_lines:]}
            sm1 = {r["step"] for r in file_data[1][1][skip_lines:]}
        common = sm0 & sm1
        print(f"  [比值] {file_data[0][0]}/{file_data[1][0]} "
              f"相同训练步数(去预热): {len(common)}")

    if custom_output:
        output = os.path.abspath(custom_output)
    else:
        out_dir = os.path.dirname(os.path.abspath(valid_files[0]))
        output = os.path.join(out_dir, "training_time_analysis.xlsx")
    print(f"\n  生成 Excel: {output}")

    labels = [label for label, _ in file_data]
    try:
        fluctuation = write_excel(file_data, output, skip_steps=skip_steps,
                                  max_step=max_step, stride=stride,
                                  chart_max_steps=chart_max_steps)
    except PermissionError:
        from datetime import datetime
        out_dir2 = os.path.dirname(output)
        base = os.path.splitext(os.path.basename(output))[0]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = os.path.join(out_dir2, f"{base}_{ts}.xlsx")
        print(f"  [提示] 原文件被占用，改用: {output}")
        fluctuation = write_excel(file_data, output, skip_steps=skip_steps,
                                  max_step=max_step, stride=stride,
                                  chart_max_steps=chart_max_steps)

    if max_step > 0:
        n_comp_total = sum(
            len([r for r in recs[skip_lines:] if r["step"] <= max_step])
            for _, recs in file_data
        )
    else:
        n_comp_total = sum(len(r) - skip_lines for _, r in file_data)
    print(f"  [完成] 步幅={stride}（{'10步打印' if stride >= 5 else '单步打印'}），"
          f"明细共 {sum(len(r) for _, r in file_data)} 条日志，"
          f"对比共 {n_comp_total} 条已写入。")

    # ---- 自动生成 Markdown 报告 ----
    if not args.no_md:
        try:
            md_path = generate_md_report(output, skip_steps=skip_steps,
                                         max_step=max_step, stride=stride)
            if md_path:
                print(f"  生成 MD 报告: {md_path}")
        except Exception as e:
            print(f"  [MD报告] 生成失败（不影响 Excel）: {e}")

    print("=" * 56)

    print_fluctuation_analysis(fluctuation, labels)

    if not args.inputs:
        _pause()
    return 0


if __name__ == "__main__":
    sys.exit(main())