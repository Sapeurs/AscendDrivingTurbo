#!/usr/bin/env python3
"""
训练日志自动解析工具
====================
解析 DEBUG 日志，提取关键指标，输出结构化统计数据。

使用方法:
  python parse_debug_log.py <log_file> [--output <output_file>] [--tags <tag1,tag2,...>]

示例:
  python parse_debug_log.py train.log
  python parse_debug_log.py train.log --output stats.json
  python parse_debug_log.py train.log --tags STEP,TRAIN_STEP_PROFILE,WORKER_SLOW
"""

import re
import sys
import json
import argparse
from collections import defaultdict
from pathlib import Path


# ============================================================================
# 日志标签正则表达式
# ============================================================================
TAG_PATTERNS = {
    'STEP': re.compile(
        r'\[STEP\]\s+rank=\s*(\d+)\s+step=\s*(\d+)\s+iter=\s*(\d+)\s+'
        r'epoch=(\d+)\s+before=([\d.]+)s\s+train=([\d.]+)s\s+'
        r'after=([\d.]+)s\s+total=([\d.]+)s\s+data_load=([\d.]+)s\s+'
        r'gpu_idle=([\d.]+)s\s+sync_after=([\d.]+)s'
    ),
    'TRAIN_STEP_PROFILE': re.compile(
        r'\[TRAIN_STEP_PROFILE\]\s+rank=\s*(\d+)\s+step=\s*(\d+)\s+'
        r'preproc=([\d.]+)s\s+forward=([\d.]+)s\s+parse_loss=([\d.]+)s\s+'
        r'backward=([\d.]+)s\s+opt_step=([\d.]+)s\s+zero_grad=([\d.]+)s\s+'
        r'total=([\d.]+)s'
    ),
    'CROSS_RANK_SPIKE': re.compile(
        r'\[CROSS-RANK SPIKE\]\s+step=(\d+)\s+times=\[([\d.,\s]+)\]\s+'
        r'max=([\d.]+)s\s+min=([\d.]+)s\s+ratio=([\d.]+)x'
    ),
    'DL_GET_DATA_BLOCKED': re.compile(
        r'\[DL GET_DATA BLOCKED\]\s+rank=\s*(\d+)\s+wait=([\d.]+)s\s+'
        r'rcvd=(\d+)\s+send=(\d+)\s+pending=(\d+)\s+outstanding=(\d+)\s+'
        r'qsize=(-?\d+)'
    ),
    'DL_NEXT_DATA': re.compile(
        r'\[DL NEXT_DATA\]\s+rank=\s*(\d+)\s+rcvd=\s*(\d+)\s+'
        r'next_time=([\d.]+)s\s+gap=([\d.]+)s\s+'
        r'pending=(\d+)\s+outstanding=(\d+)\s+nw=(\d+)\s+pf=(\d+)\s+'
        r'qsize=(-?\d+)'
    ),
    'WORKER_SLOW': re.compile(
        r'\[WORKER SLOW\]\s+rank=\s*(\d+)\s+pid=\s*(\d+)\s+idx=\s*(\d+)\s+'
        r'(?:qgap=([\d.]+)s\s+)?getinfo=([\d.]+)s\s+pio=([\d.]+)s\s+'
        r'task=([\d.]+)s\s+pack=([\d.]+)s\s+total=([\d.]+)s'
    ),
    'WORKER_TASK_DETAIL': re.compile(
        r'\[WORKER TASK DETAIL\]\s+rank=\s*(\d+)\s+pid=\s*(\d+)\s+'
        r'idx=\s*(\d+)\s+task=([\d.]+)s\s+breakdown=\[(.+?)\]'
    ),
    'FETCH_BATCH': re.compile(
        r'\[FETCH BATCH\]\s+lr=(\d+)\s+pid=(\d+)\s+n_samples=(\d+)\s+'
        r'total_getitem=([\d.]+)s\s+max_sample=([\d.]+)s\s+max_idx=(\d+)\s+'
        r'min_sample=([\d.]+)s\s+per_sample=\[([\d.,\s]+)\]'
    ),
    'FETCH_SAMPLE_SLOW': re.compile(
        r'\[FETCH SAMPLE SLOW\]\s+lr=(\d+)\s+pid=(\d+)\s+'
        r'dataset_idx=(\d+)\s+sample_slot=(\d+)/(\d+)\s+time=([\d.]+)s'
    ),
    'QUEUE_PUT_SLOW': re.compile(
        r'\[QUEUE PUT SLOW\]\s+pid=(\d+)\s+blocked=([\d.]+)s'
    ),
    'QUEUE_GET_SLOW': re.compile(
        r'\[QUEUE GET SLOW\]\s+pid=(\d+)\s+blocked=([\d.]+)s'
    ),
    'PREFETCH_HEALTH': re.compile(
        r'\[PREFETCH HEALTH\]\s+rank=\s*(\d+)\s+step=\s*(\d+)\s+'
        r'nw=(\d+)\s+pf=(\d+)\s+pf_max=(\d+)\s+\|\s+'
        r'pending\[min=(\d+)\s+max=(\d+)\s+avg=([\d.]+)\]\s+'
        r'qsize\[min=(-?\d+)\s+max=(-?\d+)\s+avg=([\d.-]+)\]\s+'
        r'fill=(\d+)%\s+health=(\w+)\s+starve_total=(\d+)/(\d+)'
    ),
    'QUEUE_DEPTH': re.compile(
        r'\[QUEUE_DEPTH\]\s+rank=\s*(\d+)\s+step=\s*(\d+)\s+'
        r'data_load=([\d.]+)s\s+qsize=(-?\d+)\s+pending=(\d+)\s+'
        r'EXHAUSTED=(\w+)'
    ),
    'EPOCH_QUEUE_SUMMARY': re.compile(
        r'\[EPOCH QUEUE SUMMARY\]\s+rank=\s*(\d+)\s+epoch=(\d+)\s+'
        r'steps=(\d+)\s+'
        r'pending\[min=(\d+)\s+max=(\d+)\s+avg=([\d.]+)\]\s+'
        r'drain_count\(pending=0\)=(\d+)/(\d+)\s+'
        r'qsize\[avg=([\d.-]+)\s+max=(-?\d+)\s+zeros=(\d+)\]\s+'
        r'starve_steps=(\d+)/(\d+)'
    ),
    'SBN_SLOW': re.compile(
        r'\[SBN SLOW\]\s+rank=(\d+)\s+module=(\S+)\s+'
        r'allgather_time=([\d.]+)s'
    ),
    'IO_DETAIL': re.compile(
        r'\[IO DETAIL\]\s+pid=(\d+)\s+transform=(\S+)\s+time=([\d.]+)s'
    ),
    'WORKER_DIAG': re.compile(
        r'\[WORKER DIAG\]\s+lr=(\d+)\s+wid=(\d+)\s+pid=\s*(\d+)\s+'
        r'iter=\s*(\d+)\s+idx=\s*(\d+)\s+nw=(\d+)\s+pf_idx=\s*(\d+)\s+'
        r'idx_wait=([\d.]+)s\s+fetch=([\d.]+)s\s+put=([\d.]+)s\s+'
        r'total=([\d.]+)s\s+idle=([\d.]+)s'
    ),
    'MOD_DIAG': re.compile(
        r'\[MOD_DIAG\]\s+(.+)'
    ),
}

# 旧格式兼容: backward_opt 而非 backward + opt_step
TAG_PATTERNS['TRAIN_STEP_PROFILE_LEGACY'] = re.compile(
    r'\[TRAIN_STEP_PROFILE\]\s+rank=\s*(\d+)\s+step=\s*(\d+)\s+'
    r'preproc=([\d.]+)s\s+forward=([\d.]+)s\s+parse_loss=([\d.]+)s\s+'
    r'backward_opt=([\d.]+)s\s+total=([\d.]+)s'
)


# ============================================================================
# 统计工具函数
# ============================================================================
def compute_stats(values):
    """计算统计指标。"""
    if not values:
        return {}
    values_sorted = sorted(values)
    n = len(values_sorted)
    return {
        'count': n,
        'min': round(values_sorted[0], 4),
        'max': round(values_sorted[-1], 4),
        'avg': round(sum(values) / n, 4),
        'p50': round(values_sorted[n // 2], 4),
        'p95': round(values_sorted[int(n * 0.95)], 4) if n >= 20 else None,
        'p99': round(values_sorted[int(n * 0.99)], 4) if n >= 100 else None,
    }


def parse_log_file(log_path, target_tags=None):
    """解析日志文件，提取所有 DEBUG 标签数据。"""
    results = defaultdict(list)

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line_no, line in enumerate(f, 1):
            for tag_name, pattern in TAG_PATTERNS.items():
                if target_tags and tag_name not in target_tags:
                    continue
                m = pattern.search(line)
                if m:
                    results[tag_name].append({
                        'line': line_no,
                        'groups': m.groups(),
                        'raw': line.strip()
                    })
                    break  # 一行只匹配一个标签

    return results


def generate_summary(results, warmup_skip=10):
    """生成统计摘要。

    Args:
        results: parse_log_file 返回的标签数据
        warmup_skip: 跳过前 N 步（预热阶段），默认 10。
                     对带 step 字段的标签（STEP, TRAIN_STEP_PROFILE,
                     CROSS_RANK_SPIKE, DL_GET_DATA_BLOCKED 等）生效。
                     Worker 侧标签（WORKER_SLOW, IO_DETAIL 等）不受影响。
    """
    summary = {'_warmup_skip': warmup_skip}

    # [STEP] 统计 — 过滤 step < warmup_skip
    if 'STEP' in results:
        totals = []
        trains = []
        data_loads = []
        befores = []
        afters = []
        sync_afters = []
        for entry in results['STEP']:
            g = entry['groups']
            step = int(g[1])
            if step < warmup_skip:
                continue
            befores.append(float(g[4]))
            trains.append(float(g[5]))
            afters.append(float(g[6]))
            totals.append(float(g[7]))
            data_loads.append(float(g[8]))
            sync_afters.append(float(g[10]))
        summary['STEP'] = {
            'total': compute_stats(totals),
            'train': compute_stats(trains),
            'data_load': compute_stats(data_loads),
            'before': compute_stats(befores),
            'after': compute_stats(afters),
            'sync_after': compute_stats(sync_afters),
            'slow_steps': sum(1 for t in totals if t > 8.0),
            'slow_ratio': round(
                sum(1 for t in totals if t > 8.0) / max(len(totals), 1) * 100, 2
            ),
        }

    # [TRAIN_STEP_PROFILE] 统计 — 过滤 step < warmup_skip
    for key in ('TRAIN_STEP_PROFILE', 'TRAIN_STEP_PROFILE_LEGACY'):
        if key in results:
            preprocs = []
            forwards = []
            parse_losses = []
            backwards = []
            opt_steps = []
            for entry in results[key]:
                g = entry['groups']
                step = int(g[1])
                if step < warmup_skip:
                    continue
                g = entry['groups']
                preprocs.append(float(g[2]))
                forwards.append(float(g[3]))
                parse_losses.append(float(g[4]))
                if key == 'TRAIN_STEP_PROFILE':
                    backwards.append(float(g[5]))
                    opt_steps.append(float(g[6]))
                else:
                    backwards.append(float(g[5]))
                    opt_steps.append(None)
            summary['TRAIN_STEP_PROFILE'] = {
                'preproc': compute_stats(preprocs),
                'forward': compute_stats(forwards),
                'parse_loss': compute_stats(parse_losses),
                'backward': compute_stats([b for b in backwards if b is not None]),
            }
            if any(o is not None for o in opt_steps):
                summary['TRAIN_STEP_PROFILE']['opt_step'] = compute_stats(
                    [o for o in opt_steps if o is not None]
                )

    # [DL GET_DATA BLOCKED] 统计 — 过滤 rcvd < warmup_skip（rcvd 等价已消费步数）
    if 'DL_GET_DATA_BLOCKED' in results:
        waits = []
        qsizes = []
        for entry in results['DL_GET_DATA_BLOCKED']:
            g = entry['groups']
            rcvd = int(g[2])
            if rcvd < warmup_skip:
                continue
            waits.append(float(g[1]))
            qsizes.append(int(g[6]))
        summary['DL_GET_DATA_BLOCKED'] = {
            'wait': compute_stats(waits),
            'qsize_zero_count': sum(1 for q in qsizes if q == 0),
            'trigger_count': len(waits),
        }

    # [WORKER SLOW] 统计
    if 'WORKER_SLOW' in results:
        totals = []
        pios = []
        tasks = []
        getinfos = []
        packs = []
        for entry in results['WORKER_SLOW']:
            g = entry['groups']
            getinfos.append(float(g[4]))
            pios.append(float(g[5]))
            tasks.append(float(g[6]))
            packs.append(float(g[7]))
            totals.append(float(g[8]))
        summary['WORKER_SLOW'] = {
            'total': compute_stats(totals),
            'pio': compute_stats(pios),
            'task': compute_stats(tasks),
            'getinfo': compute_stats(getinfos),
            'pack': compute_stats(packs),
            'trigger_count': len(totals),
        }

    # [FETCH BATCH] 统计
    if 'FETCH_BATCH' in results:
        total_getitems = []
        spreads = []
        for entry in results['FETCH_BATCH']:
            g = entry['groups']
            total_getitems.append(float(g[3]))
            max_s = float(g[4])
            min_s = float(g[6])
            spreads.append(max_s - min_s)
        summary['FETCH_BATCH'] = {
            'total_getitem': compute_stats(total_getitems),
            'spread': compute_stats(spreads),
            'long_tail_count': sum(1 for s in spreads if s > 2.0),
        }

    # [PREFETCH HEALTH] 统计
    if 'PREFETCH_HEALTH' in results:
        healths = defaultdict(int)
        for entry in results['PREFETCH_HEALTH']:
            g = entry['groups']
            health = g[12]
            healths[health] += 1
        summary['PREFETCH_HEALTH'] = {
            'health_distribution': dict(healths),
            'trigger_count': len(results['PREFETCH_HEALTH']),
        }

    # [QUEUE_DEPTH] 统计
    if 'QUEUE_DEPTH' in results:
        exhausted_count = 0
        for entry in results['QUEUE_DEPTH']:
            g = entry['groups']
            if g[4] == 'True':
                exhausted_count += 1
        summary['QUEUE_DEPTH'] = {
            'exhausted_count': exhausted_count,
            'trigger_count': len(results['QUEUE_DEPTH']),
        }

    # [CROSS-RANK SPIKE] 统计 — 过滤 step < warmup_skip
    if 'CROSS_RANK_SPIKE' in results:
        ratios = []
        for entry in results['CROSS_RANK_SPIKE']:
            g = entry['groups']
            step = int(g[0])
            if step < warmup_skip:
                continue
            ratios.append(float(g[4]))
        summary['CROSS_RANK_SPIKE'] = {
            'trigger_count': len(ratios),
            'ratio': compute_stats(ratios),
        }

    # [SBN SLOW] 统计
    if 'SBN_SLOW' in results:
        summary['SBN_SLOW'] = {'trigger_count': len(results['SBN_SLOW'])}

    # [IO DETAIL] 统计
    if 'IO_DETAIL' in results:
        transform_counts = defaultdict(list)
        for entry in results['IO_DETAIL']:
            g = entry['groups']
            transform_counts[g[1]].append(float(g[2]))
        summary['IO_DETAIL'] = {
            'transform_stats': {
                name: compute_stats(times)
                for name, times in transform_counts.items()
            },
            'trigger_count': len(results['IO_DETAIL']),
        }

    # [WORKER DIAG] 统计
    if 'WORKER_DIAG' in results:
        fetches = []
        idx_waits = []
        idles = []
        puts = []
        for entry in results['WORKER_DIAG']:
            g = entry['groups']
            idx_waits.append(float(g[7]))
            fetches.append(float(g[8]))
            puts.append(float(g[9]))
            idles.append(float(g[11]))
        summary['WORKER_DIAG'] = {
            'fetch': compute_stats(fetches),
            'idx_wait': compute_stats(idx_waits),
            'idle': compute_stats(idles),
            'put': compute_stats(puts),
        }

    # [EPOCH QUEUE SUMMARY]
    if 'EPOCH_QUEUE_SUMMARY' in results:
        for entry in results['EPOCH_QUEUE_SUMMARY']:
            g = entry['groups']
            summary['EPOCH_QUEUE_SUMMARY'] = {
                'epoch': int(g[1]),
                'steps': int(g[2]),
                'pending_min': int(g[3]),
                'pending_max': int(g[4]),
                'pending_avg': float(g[5]),
                'drain_count': f"{g[6]}/{g[7]}",
                'qsize_avg': float(g[8]),
                'qsize_max': int(g[9]),
                'qsize_zeros': int(g[10]),
                'starve_steps': f"{g[11]}/{g[12]}",
            }

    return summary


# ============================================================================
# 主函数
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description='解析 DEBUG 训练日志，提取关键指标')
    parser.add_argument('log_file', help='日志文件路径')
    parser.add_argument('--output', '-o', help='输出 JSON 文件路径')
    parser.add_argument('--tags', '-t',
                        help='只解析指定标签（逗号分隔）')
    parser.add_argument('--warmup-skip', '-w', type=int, default=10,
                        help='跳过前 N 步（预热阶段），默认 10')
    args = parser.parse_args()

    warmup_skip = args.warmup_skip

    target_tags = None
    if args.tags:
        target_tags = set(args.tags.split(','))

    log_path = Path(args.log_file)
    if not log_path.exists():
        print(f"错误: 文件不存在: {log_path}")
        sys.exit(1)

    print(f"正在解析: {log_path}")
    results = parse_log_file(str(log_path), target_tags)

    print(f"\n匹配到的标签统计:")
    for tag, entries in sorted(results.items()):
        print(f"  [{tag}]: {len(entries)} 条")

    summary = generate_summary(results, warmup_skip=warmup_skip)

    # 输出
    output_data = {
        'file': str(log_path),
        'warmup_skip': warmup_skip,
        'tag_counts': {tag: len(entries)
                       for tag, entries in results.items()},
        'summary': summary,
    }

    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"\n统计结果已保存到: {args.output}")
    else:
        print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
