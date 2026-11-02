#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""msProbe dump 产物完整性体检。

用法:
    python3 check_dump.py <dump_path> [--expect-steps 0,1] [--expect-ranks 0,3-7] [-v]

退出码: 0=PASS(可有 WARN)  1=存在 FAIL
纯标准库, 在 NPU 容器内直接运行。
"""
import argparse
import json
import os
import sys

PROC_DIR_WORDS = ("rank", "proc")


def parse_id_spec(spec):
    """'0,1' / '4-6' / '0' 混合 → set[int]; None 表示不检查。"""
    if not spec:
        return None
    wanted = set()
    for token in spec.replace("，", ",").split(","):
        token = token.strip().strip('"')
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-", 1)
            wanted.update(range(int(lo), int(hi) + 1))
        else:
            wanted.add(int(token))
    return wanted


def human(nbytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024 or unit == "TB":
            return f"{nbytes:.1f}{unit}"
        nbytes /= 1024.0


def scan_tensor_dir(path, verbose):
    count, size = 0, 0
    for root, _, files in os.walk(path):
        for f in files:
            if f.endswith((".pt", ".npy")):
                count += 1
                try:
                    size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    return count, size


def inspect_dump_json(path, verbose):
    """返回 (entries, null_stat_entries, nan_entries, has_md5, error_msg)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        return 0, 0, 0, False, f"dump.json 解析失败: {exc}"
    data = payload.get("data", {})
    entries = len(data)
    null_stat = 0
    nan_cnt = 0
    has_md5 = False
    for item in data.values():
        values = []
        if isinstance(item, dict):
            if item.get("is_nan"):
                nan_cnt += 1
            for key in ("input_args", "output", "input"):
                values.extend(v for v in item.get(key) or [] if isinstance(v, dict))
            for group in ("parameters",):
                for v in (item.get(group) or {}).values():
                    if isinstance(v, dict):
                        values.append(v)
        for tensor in values:
            if tensor.get("Max") is None and tensor.get("Min") is None \
                    and tensor.get("Mean") is None and tensor.get("Norm") is None \
                    and "md5" not in tensor and not tensor.get("is_nan"):
                null_stat += 1
            if "md5" in tensor:
                has_md5 = True
            if tensor.get("is_nan"):
                nan_cnt += 1
    if not entries and payload.get("task") != "structure":
        return entries, null_stat, nan_cnt, has_md5, "dump.json 的 data 为空(未采到数据)"
    return entries, null_stat, nan_cnt, has_md5, None


def _proc_id(name):
    """'rank0'→0, 'proc123'→123; 纯 'rank'/'proc'(单卡 rank:[] 时 msprobe 落盘的目录名无数字后缀)→0。"""
    import re
    m = re.search(r'(\d+)$', name)
    return int(m.group(1)) if m else 0


def check_proc_dir(step, proc, verbose):
    """返回 (status, entries, tensor_cnt, tensor_size, notes)."""
    notes = []
    status = "PASS"
    djson = os.path.join(proc, "dump.json")
    entries = null_stat = nan_cnt = 0
    has_md5 = False
    tensor_cnt, tensor_size = 0, 0

    if os.path.isdir(os.path.join(proc, "dump_tensor_data")):
        tensor_cnt, tensor_size = scan_tensor_dir(os.path.join(proc, "dump_tensor_data"), verbose)

    if not os.path.isfile(djson):
        hint = "疑似异常终止(stop() 未完成)" if tensor_cnt else "目录无任何数据"
        return "FAIL", 0, 0, 0, [f"缺少 dump.json: {hint}"]

    entries, null_stat, nan_cnt, has_md5, err = inspect_dump_json(djson, verbose)
    if err:
        status = "FAIL"
        notes.append(err)
    if null_stat and verbose:
        notes.append(f"{null_stat} 个 tensor 统计量全 null(bool/NZ/None 属正常)")
    if nan_cnt:
        notes.append(f"nan_check: {nan_cnt} 个 API is_nan=1")
    if has_md5 and verbose:
        notes.append("dump.json 含 CRC-32 校验值(md5/xor 模式)")

    for name, optional_note in (("stack.json", None), ("construct.json",
                               "为空: level=L1 属正常, 构图比对需 L0/mix")):
        fp = os.path.join(proc, name)
        if not os.path.isfile(fp):
            notes.append(f"缺少 {name}(extra_info=false? 或落盘不全)")
        elif optional_note and os.path.getsize(fp) <= 20:
            notes.append(f"{name} {optional_note}")

    elog = os.path.join(proc, "dump_error_info.log")
    if os.path.isfile(elog):
        status = "FAIL"
        try:
            with open(elog, "r", encoding="utf-8", errors="replace") as fh:
                tail = [ln.strip() for ln in fh.readlines() if ln.strip()][-3:]
            notes.append("dump_error_info.log: " + " | ".join(tail))
        except OSError:
            notes.append("存在 dump_error_info.log")
    return status, entries, tensor_cnt, tensor_size, notes


def main():
    ap = argparse.ArgumentParser(description="msProbe dump 产物体检")
    ap.add_argument("dump_path")
    ap.add_argument("--expect-steps", default="", help="期望 step 集合, 如 0,1 或 4-6")
    ap.add_argument("--expect-ranks", default="", help="期望 rank 集合(单卡不填)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    root = os.path.abspath(args.dump_path)
    if not os.path.isdir(root):
        print(f"[FAIL] 目录不存在: {root}")
        return 1

    step_dirs = sorted(
        (d for d in os.listdir(root) if d.startswith("step") and d[4:].isdigit()
         and os.path.isdir(os.path.join(root, d))),
        key=lambda s: int(s[4:]))
    if not step_dirs:
        print(f"[FAIL] {root} 下无 step{{N}} 目录 —— dump 未启动或未落盘(检查 start/stop/step、config 路径)")
        return 1

    want_steps = parse_id_spec(args.expect_steps)
    want_ranks = parse_id_spec(args.expect_ranks)
    if want_steps is not None:
        missing = want_steps - {int(s[4:]) for s in step_dirs}
        if missing:
            print(f"[WARN] 缺少期望 step: {sorted(missing)} (step 需为脚本中真实存在的迭代号)")

    overall = 0
    rows = []
    for step in step_dirs:
        step_path = os.path.join(root, step)
        procs = sorted(d for d in os.listdir(step_path)
                       if d.startswith(PROC_DIR_WORDS) and os.path.isdir(os.path.join(step_path, d)))
        ranks = {_proc_id(p) for p in procs if p.startswith("rank")}
        if want_ranks is not None:
            miss = want_ranks - ranks
            if miss:
                print(f"[WARN] {step}: 缺少期望 rank {sorted(miss)}(检查卡数与 config 'rank')")
        if not procs:
            rows.append((step, "-", 0, 0, "-", ["step 目录为空(无 rank/proc 子目录)"], "FAIL"))
            continue
        for p in procs:
            status, entries, tcnt, tsize, notes = check_proc_dir(step, os.path.join(step_path, p), args.verbose)
            if status == "FAIL":
                overall = 1
            rows.append((step, p, entries, tcnt, human(tsize) if tsize else "-", notes, status))

    print(f"\n{'step':<8}{'进程目录':<12}{'条目数':>8}{'tensor文件':>10}{'tensor量':>10}  状态")
    print("-" * 72)
    for step, p, entries, tcnt, tsize, notes, status in rows:
        print(f"{step:<8}{p:<12}{entries:>8}{tcnt:>10}{tsize:>10}  {status}")
        for n in notes:
            print(f"    - {n}")

    banner = "[FAIL] 存在失败项, 见上方 note" if overall else "[PASS] dump 产物结构完整"
    print("\n" + banner)
    print("下一步: msprobe compare -tp <target>/step0 -gp <golden>/step0 -o ./out")
    return overall


if __name__ == "__main__":
    sys.exit(main())
