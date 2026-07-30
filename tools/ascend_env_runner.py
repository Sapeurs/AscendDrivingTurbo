#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
ascend_env_runner.py - 昇腾 NPU 训练环境变量优化工具执行器

功能：
    - list       列出所有已登记环境变量及元数据（分类/默认值/取值范围/说明）
    - profiles   列出所有场景预设及说明
    - diagnose   诊断当前环境变量配置（对比场景预设或全量健康检查）
    - dump       将场景预设导出为可被 source 的 shell 脚本
    - apply      应用场景预设环境变量到当前进程（并生成 source 脚本）
    - diff       检测同一变量在不同场景预设间的取值不一致

使用方式：
    python ascend_env_runner.py list
    python ascend_env_runner.py profiles
    python ascend_env_runner.py diagnose [profile]
    python ascend_env_runner.py dump <profile> [-o output.sh]
    python ascend_env_runner.py apply <profile> [-o output.sh]
    python ascend_env_runner.py diff

依赖：
    本文件需要同目录下的 ascend_env_core.py 模块。
"""

import os
import sys
import argparse
from datetime import datetime
from typing import List, Dict, Optional

# 导入核心模块
from ascend_env_core import (
    log_message,
    ENV_REGISTRY,
    SCENE_PROFILES,
    STATE_SYMBOL,
    STATE_ERROR,
    STATE_WARN,
    STATE_UNSET,
    STATE_OK,
    STATE_INFO,
    get_profile,
    collect_actual_envs,
    diagnose_against_profile,
    diagnose_all_registered,
    render_source_script,
    detect_inconsistencies,
    detect_conflicts,
    detect_incomplete_combinations,
    save_snapshot,
    load_snapshot,
    compare_snapshots,
    match_profile,
    export_current_profile,
    generate_reference_doc,
    ProfileNotFoundError,
    AscendEnvError,
    CAT_PERF, CAT_MEM, CAT_HCCL, CAT_RDMA, CAT_DEVICE, CAT_DIST,
)

# ==============
# 全局配置
# ==============
DEFAULT_DUMP_DIR = "./ascend_env_scripts"   # dump/apply 默认输出目录

# 分类中文标题
CATEGORY_TITLES = {
    CAT_PERF: "性能优化",
    CAT_MEM: "内存管理",
    CAT_HCCL: "HCCL 通信",
    CAT_RDMA: "RDMA 通信",
    CAT_DEVICE: "设备控制",
    CAT_DIST: "分布式基础",
    "unknown": "其他",
}


def _print_separator(title: str = "", char: str = "=", width: int = 70) -> None:
    """打印分隔线，可带标题"""
    if title:
        pad = max(0, width - len(title) - 2)
        left = pad // 2
        right = pad - left
        print(f"{char * left} {title} {char * right}")
    else:
        print(char * width)


def cmd_list(args: argparse.Namespace) -> int:
    """
    列出所有已登记环境变量及元数据

    输出按分类分组，展示：环境变量名、默认值、取值范围/枚举、说明
    """
    _print_separator("昇腾环境变量登记表")
    print(f"共 {len(ENV_REGISTRY)} 项，按分类分组展示")
    print()

    # 按分类分组
    by_category: Dict[str, List[str]] = {}
    for key, meta in ENV_REGISTRY.items():
        cat = meta.get("category", "unknown")
        by_category.setdefault(cat, []).append(key)

    cat_order = [CAT_PERF, CAT_MEM, CAT_HCCL, CAT_RDMA, CAT_DEVICE, CAT_DIST, "unknown"]
    for cat in cat_order:
        keys = by_category.get(cat, [])
        if not keys:
            continue
        _print_separator(f"{CATEGORY_TITLES.get(cat, cat)}（{len(keys)} 项）", char="-")
        for key in keys:
            meta = ENV_REGISTRY[key]
            default = meta.get("default", "(无)")
            allowed = meta.get("allowed_values")
            value_range = meta.get("value_range")
            fmt = meta.get("required_format")

            if allowed is not None:
                constraint = f"枚举: {allowed}"
            elif value_range is not None:
                constraint = f"范围: [{value_range[0]}, {value_range[1]}]"
            elif fmt is not None:
                constraint = f"格式: {fmt}"
            else:
                constraint = "(无约束)"

            scenes = ", ".join(meta.get("scenes", []))
            print(f"  {key}")
            print(f"      默认: {default}  |  {constraint}")
            print(f"      说明: {meta.get('description', '')}")
            print(f"      备注: {meta.get('note', '')}")
            print(f"      场景: {scenes}")
            print()
    return 0


def cmd_profiles(args: argparse.Namespace) -> int:
    """
    列出所有场景预设及说明

    展示：场景名、说明、包含的环境变量数量、注意事项
    """
    _print_separator("场景预设配置")
    print(f"共 {len(SCENE_PROFILES)} 个预设")
    print()

    for name, profile in SCENE_PROFILES.items():
        _print_separator(f"{name}（{len(profile['envs'])} 项）", char="-")
        print(f"  说明: {profile['description']}")
        print(f"  注意: {profile['notes']}")
        print(f"  变量:")
        for env_key, value in profile["envs"].items():
            print(f"    {env_key} = {value}")
        print()
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    """
    诊断当前环境变量配置

    模式：
        - diagnose [profile]: 对比指定场景预设，输出预期 vs 实际差异
        - diagnose --all: 对全部已登记变量做健康检查
    """
    _print_separator("昇腾环境变量诊断")
    print(f"诊断时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    actual_envs = collect_actual_envs()

    # 检测设备环境（可选，失败则跳过）
    npu_hint = _detect_device_hint()
    if npu_hint:
        print(npu_hint)
    print()

    if args.all:
        report = diagnose_all_registered(actual_envs)
        print("诊断模式: 全量健康检查（所有已登记变量）")
    else:
        profile_name = args.profile
        if profile_name is None:
            # 未指定 profile 且未 --all，默认全量检查
            report = diagnose_all_registered(actual_envs)
            print("诊断模式: 全量健康检查（未指定场景，使用 --all 等效）")
        else:
            try:
                report = diagnose_against_profile(profile_name, actual_envs)
                profile = get_profile(profile_name)
                print(f"诊断模式: 对比场景预设 [{profile_name}]")
                print(f"  预设说明: {profile['description']}")
            except ProfileNotFoundError as e:
                print(f"错误: {e}")
                return 1

    print()
    _print_separator("诊断报告", char="-")

    # 统计
    stats = {STATE_OK: 0, STATE_WARN: 0, STATE_ERROR: 0, STATE_UNSET: 0, STATE_INFO: 0}
    for item in report:
        stats[item["state"]] = stats.get(item["state"], 0) + 1

    # 表头
    print(f"{'状态':<10}{'环境变量':<32}{'预期':<22}{'实际':<22}{'说明'}")
    print("-" * 110)
    for item in report:
        symbol = STATE_SYMBOL.get(item["state"], "[?]     ")
        expected = str(item.get("expected", ""))[:20]
        actual = str(item.get("actual", ""))[:20]
        print(f"{symbol:<10}{item['env']:<32}{expected:<22}{actual:<22}{item['message']}")

    print("-" * 110)
    print("统计: "
          f"正确 {stats.get(STATE_OK, 0)} | "
          f"可优化 {stats.get(STATE_WARN, 0)} | "
          f"错误 {stats.get(STATE_ERROR, 0)} | "
          f"未设置 {stats.get(STATE_UNSET, 0)} | "
          f"信息 {stats.get(STATE_INFO, 0)}")

    # 给出修复建议
    _print_fix_suggestions(report, args)

    # 冲突与组合检测
    scene = args.profile if not args.all else None
    conflicts = detect_conflicts(collect_actual_envs(), scene)
    incomplete = detect_incomplete_combinations(collect_actual_envs())
    if conflicts or incomplete:
        print()
        _print_separator("冲突与组合检测", char="-")
    if conflicts:
        print("[冲突] 存在互斥配置:")
        for c in conflicts:
            print(f"  - {c['name']}: {c['detail']}")
            print(f"      {c['reason']}")
    if incomplete:
        print("[组合] 未完整配置的组合:")
        for item in incomplete:
            print(f"  - {item['name']}: 已设 {item['set']}，缺失 {item['missing']}")
            print(f"      {item['reason']}")

    log_message(f"诊断完成: {stats}, 冲突 {len(conflicts)}, 组合不完整 {len(incomplete)}")
    # 有错误返回 2，有告警或冲突返回 1，否则 0
    if stats.get(STATE_ERROR, 0) > 0:
        return 2
    if stats.get(STATE_WARN, 0) > 0 or conflicts:
        return 1
    return 0


def _detect_device_hint() -> str:
    """
    尝试检测 NPU/CUDA 设备状态，返回提示字符串

    说明:
        尝试 import 同目录 device_check 模块；失败或异常时返回安全提示。
        在无 NPU 环境（如本地 macOS）下优雅降级。
    """
    try:
        import device_check  # type: ignore
        device_check.npu_available_check()
        device_check.cuda_available_check()
        npu = device_check.is_npu_available()
        cuda = device_check.is_cuda_available()
        return f"设备状态: NPU={'可用' if npu else '不可用'}, CUDA={'可用' if cuda else '不可用'}"
    except Exception:
        return "设备状态: 无法检测（非 NPU 环境或 device_check 不可用），仅做环境变量诊断"


def _print_fix_suggestions(report: List[Dict[str, str]], args: argparse.Namespace) -> None:
    """
    根据诊断结果给出修复建议

    说明:
        - ERROR: 提示修正取值/格式
        - WARN(不一致): 提示使用对应 profile 重新 apply
        - UNSET: 提示该变量有默认值，若需优化可显式设置
    """
    errors = [r for r in report if r["state"] == STATE_ERROR]
    warns = [r for r in report if r["state"] == STATE_WARN]
    unsets = [r for r in report if r["state"] == STATE_UNSET]

    if not errors and not warns and not unsets:
        print("\n[建议] 配置良好，所有变量均已按预期设置。")
        return

    print("\n[修复建议]")
    if errors:
        print("  严重问题（需修正）:")
        for item in errors:
            print(f"    - {item['env']}: {item['message']}")
    if warns:
        print("  配置不一致（建议对齐场景预设）:")
        profile_name = args.profile if not args.all else None
        for item in warns:
            print(f"    - {item['env']}: 预期 {item.get('expected')}, 实际 {item.get('actual')}")
        if profile_name:
            print(f"    可执行: python ascend_env_runner.py apply {profile_name}")
        else:
            print("    可执行: python ascend_env_runner.py profiles 查看可用预设")
    if unsets:
        print(f"  未设置变量（{len(unsets)} 项使用默认值，按需显式设置以获得最佳性能）")


def cmd_dump(args: argparse.Namespace) -> int:
    """
    将场景预设导出为可被 source 的 shell 脚本
    """
    profile_name = args.profile
    try:
        script_content = render_source_script(profile_name)
    except ProfileNotFoundError as e:
        print(f"错误: {e}")
        return 1

    # 确定输出路径
    if args.output:
        output_path = args.output
    else:
        os.makedirs(DEFAULT_DUMP_DIR, exist_ok=True)
        output_path = os.path.join(DEFAULT_DUMP_DIR, f"env_{profile_name}.sh")

    # 绝对路径
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(script_content)

    print(f"[OK] 场景预设 [{profile_name}] 已导出到: {output_path}")
    print(f"     使用方式: source {output_path}")
    print()
    print(script_content)

    log_message(f"dump 场景 {profile_name} -> {output_path}")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    """
    应用场景预设环境变量

    说明:
        由于子进程无法修改父进程环境变量，apply 会：
            1. 生成 source 脚本到输出路径
            2. 尝试在当前进程 os.environ 中设置变量（供本工具后续使用）
            3. 提示用户 source 脚本以使配置在训练 shell 中生效
    """
    profile_name = args.profile
    try:
        profile = get_profile(profile_name)
    except ProfileNotFoundError as e:
        print(f"错误: {e}")
        return 1

    # 生成脚本
    script_content = render_source_script(profile_name)

    # 确定输出路径
    if args.output:
        output_path = args.output
    else:
        os.makedirs(DEFAULT_DUMP_DIR, exist_ok=True)
        output_path = os.path.join(DEFAULT_DUMP_DIR, f"env_{profile_name}.sh")
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(script_content)

    # 在当前进程设置环境变量（供后续逻辑使用，不影响父 shell）
    applied = 0
    for env_key, value in profile["envs"].items():
        if value == "":
            continue
        os.environ[env_key] = value
        applied += 1

    _print_separator(f"应用场景预设 [{profile_name}]")
    print(f"  说明: {profile['description']}")
    print(f"  已在当前进程设置 {applied} 个环境变量")
    print(f"  source 脚本已生成: {output_path}")
    print()
    print("[重要] 子进程无法修改父 shell 环境变量，请在训练 shell 中执行:")
    print(f"  source {output_path}")
    print()
    print("随后可运行诊断验证:")
    print(f"  python ascend_env_runner.py diagnose {profile_name}")

    log_message(f"apply 场景 {profile_name}, 生成 {output_path}, 设置 {applied} 变量")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    """
    检测同一变量在不同场景预设间的取值不一致
    """
    _print_separator("跨场景取值不一致检测")
    inconsistencies = detect_inconsistencies()

    if not inconsistencies:
        print("[OK] 各场景预设间无取值不一致")
        return 0

    print(f"共发现 {len(inconsistencies)} 个变量在不同场景中取值不同（可能是场景差异，非必然错误）:")
    print()
    print(f"{'环境变量':<32}{'取值情况'}")
    print("-" * 100)
    for item in inconsistencies:
        profiles_str = " | ".join(f"{k}={v}" for k, v in item["profiles"].items())
        print(f"{item['env']:<32}{profiles_str}")
        print(f"{'':<32}不同取值: {', '.join(item['distinct_values'])}")
        print()

    print("[说明] 取值不一致反映了不同训练场景的差异化调优策略。")
    print("       例如 ACLNN_CACHE_LIMIT 在 perf 场景更大以换取算子缓存命中率。")
    print("       建议开发者知悉差异原因，避免在错误场景套用错误取值。")
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    """
    保存当前环境变量快照到 JSON 文件

    用途：
        训练前/后保存环境快照，配合 compare 对比两次训练的环境差异，
        定位环境变化导致的性能/稳定性问题。
    """
    _print_separator("环境变量快照")
    try:
        path = save_snapshot(output_path=args.output, label=args.label)
    except Exception as e:
        print(f"快照保存失败: {e}")
        return 1

    meta_label = args.label or "(无)"
    print(f"  快照标签: {meta_label}")
    print(f"  保存路径: {path}")
    print()
    print("用途: 对比两次训练环境差异，定位问题:")
    print(f"  python ascend_env_runner.py compare <基线快照> <当前快照>")
    log_message(f"保存快照: {path}, label={meta_label}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """
    对比两个环境变量快照的差异
    """
    _print_separator("环境变量快照对比")
    try:
        snap1 = load_snapshot(args.snapshot1)
        snap2 = load_snapshot(args.snapshot2)
    except AscendEnvError as e:
        print(f"快照加载失败: {e}")
        return 1

    meta1 = snap1.get("meta", {})
    meta2 = snap2.get("meta", {})
    print(f"  基线: {meta1.get('label', '(无)')} @ {meta1.get('timestamp', '?')}")
    print(f"  当前: {meta2.get('label', '(无)')} @ {meta2.get('timestamp', '?')}")
    print()

    diffs = compare_snapshots(args.snapshot1, args.snapshot2)
    if not diffs:
        print("[OK] 两次环境快照无差异")
        return 0

    print(f"共发现 {len(diffs)} 项差异:")
    print("-" * 90)
    print(f"{'变化':<10}{'环境变量':<32}{'之前':<24}{'之后'}")
    print("-" * 90)
    change_symbol = {"added": "[新增]", "removed": "[删除]", "modified": "[修改]"}
    for d in diffs:
        sym = change_symbol.get(d["change"], "[?]")
        before = str(d["before"])[:22]
        after = str(d["after"])[:22]
        print(f"{sym:<10}{d['env']:<32}{before:<24}{after}")
    print("-" * 90)

    # 冲突变化对比
    conflicts1 = snap1.get("conflicts", [])
    conflicts2 = snap2.get("conflicts", [])
    if conflicts1 or conflicts2:
        print()
        _print_separator("冲突状态变化", char="-")
        print(f"  基线冲突: {len(conflicts1)} 项 | 当前冲突: {len(conflicts2)} 项")
        for c in conflicts2:
            print(f"  [当前冲突] {c['name']}: {c['detail']}")

    log_message(f"快照对比: {len(diffs)} 项差异")
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    """
    根据当前环境变量自动匹配最接近的场景预设
    """
    _print_separator("场景自动匹配")
    results = match_profile(top_n=args.top_n)

    for idx, r in enumerate(results):
        score_pct = round(r["match_score"] * 100, 1)
        badge = "★" if idx == 0 and r["match_score"] > 0 else " "
        _print_separator(f"{badge} {r['profile']}（匹配度 {score_pct}%）", char="-")
        print(f"  说明: {r['description']}")
        print(f"  匹配: {r['matched_count']}/{r['total']} 项一致")
        if r["mismatched"]:
            print(f"  不一致（{len(r['mismatched'])} 项）:")
            for m in r["mismatched"]:
                print(f"    - {m['env']}: 预期 {m['expected']}, 实际 {m['actual']}")
        if r["unset"]:
            print(f"  未设置（{len(r['unset'])} 项）: {', '.join(r['unset'])}")
        print()

    best = results[0]
    if best["match_score"] >= 0.9:
        print(f"[结论] 当前环境与 [{best['profile']}] 预设高度一致")
    elif best["match_score"] > 0:
        print(f"[结论] 当前环境最接近 [{best['profile']}]，但存在差异，可执行:")
        print(f"  python ascend_env_runner.py diagnose {best['profile']}")
    else:
        print("[结论] 当前环境未匹配到任何预设（可能为空环境或自定义配置）")
        print("  可执行: python ascend_env_runner.py export custom 保存当前环境为预设")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """
    将当前环境导出为自定义 JSON 预设
    """
    _print_separator("导出当前环境为预设")
    try:
        path = export_current_profile(
            output_path=args.output,
            name=args.name,
            description=args.description or ""
        )
    except Exception as e:
        print(f"导出失败: {e}")
        return 1

    print(f"  预设名: {args.name}")
    print(f"  保存路径: {path}")
    print()
    print("用途: 复用当前环境配置，或团队共享标准化配置")
    log_message(f"导出预设: {path}, name={args.name}")
    return 0


def cmd_gen_doc(args: argparse.Namespace) -> int:
    """
    从 ENV_REGISTRY 自动生成 Markdown 参考文档
    """
    _print_separator("生成参考文档")
    content = generate_reference_doc()

    if args.output:
        output_path = args.output
    else:
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "ascend_env_reference.md")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"  生成路径: {output_path}")
    print(f"  文档行数: {len(content.splitlines())}")
    print()
    print("[说明] 文档从 ENV_REGISTRY 自动生成，保证与代码登记表一致。")
    print("       修改环境变量元数据后重新生成即可同步文档。")
    log_message(f"生成参考文档: {output_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="ascend_env_runner.py",
        description="昇腾 NPU 训练环境变量优化工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python ascend_env_runner.py list\n"
            "  python ascend_env_runner.py profiles\n"
            "  python ascend_env_runner.py diagnose train\n"
            "  python ascend_env_runner.py diagnose --all\n"
            "  python ascend_env_runner.py dump perf -o env_perf.sh\n"
            "  python ascend_env_runner.py apply train\n"
            "  python ascend_env_runner.py diff\n"
            "  python ascend_env_runner.py snapshot -l train_run1\n"
            "  python ascend_env_runner.py compare snap1.json snap2.json\n"
            "  python ascend_env_runner.py match\n"
            "  python ascend_env_runner.py export custom\n"
            "  python ascend_env_runner.py gen-doc\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", help="子命令")

    # list
    sub.add_parser("list", help="列出所有已登记环境变量及元数据")

    # profiles
    sub.add_parser("profiles", help="列出所有场景预设及说明")

    # diagnose
    p_diag = sub.add_parser("diagnose", help="诊断当前环境变量配置")
    p_diag.add_argument("profile", nargs="?", default=None,
                        help="场景预设名（train/perf/bench/inference/debug）")
    p_diag.add_argument("--all", action="store_true",
                        help="对全部已登记变量做健康检查")

    # dump
    p_dump = sub.add_parser("dump", help="将场景预设导出为 source 脚本")
    p_dump.add_argument("profile", help="场景预设名")
    p_dump.add_argument("-o", "--output", default=None, help="输出文件路径")

    # apply
    p_apply = sub.add_parser("apply", help="应用场景预设环境变量")
    p_apply.add_argument("profile", help="场景预设名")
    p_apply.add_argument("-o", "--output", default=None, help="source 脚本输出路径")

    # diff
    sub.add_parser("diff", help="检测跨场景取值不一致")

    # snapshot
    p_snap = sub.add_parser("snapshot", help="保存当前环境变量快照")
    p_snap.add_argument("-o", "--output", default=None, help="输出文件路径")
    p_snap.add_argument("-l", "--label", default=None, help="快照标签（如训练任务名）")

    # compare
    p_cmp = sub.add_parser("compare", help="对比两个环境变量快照差异")
    p_cmp.add_argument("snapshot1", help="基线快照路径")
    p_cmp.add_argument("snapshot2", help="当前快照路径")

    # match
    p_match = sub.add_parser("match", help="自动匹配最接近的场景预设")
    p_match.add_argument("-n", "--top-n", type=int, default=3, help="返回前 N 个匹配场景")

    # export
    p_export = sub.add_parser("export", help="当前环境导出为自定义 JSON 预设")
    p_export.add_argument("name", help="预设名称")
    p_export.add_argument("-o", "--output", default=None, help="输出文件路径")
    p_export.add_argument("-d", "--description", default=None, help="预设描述")

    # gen-doc
    p_gen = sub.add_parser("gen-doc", help="从元数据自动生成参考文档")
    p_gen.add_argument("-o", "--output", default=None, help="输出文件路径")

    return parser


def main() -> None:
    """
    主函数：解析命令行参数并分发到对应子命令
    """
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    dispatch = {
        "list": cmd_list,
        "profiles": cmd_profiles,
        "diagnose": cmd_diagnose,
        "dump": cmd_dump,
        "apply": cmd_apply,
        "diff": cmd_diff,
        "snapshot": cmd_snapshot,
        "compare": cmd_compare,
        "match": cmd_match,
        "export": cmd_export,
        "gen-doc": cmd_gen_doc,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        return

    try:
        ret = handler(args)
        sys.exit(ret or 0)
    except ProfileNotFoundError as e:
        print(f"错误: {e}")
        sys.exit(1)
    except Exception as e:
        error_msg = f"执行异常: {e}"
        print(error_msg)
        log_message(error_msg)
        sys.exit(1)


if __name__ == "__main__":
    main()
