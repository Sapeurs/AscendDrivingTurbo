#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Remote Train - SSH 远程训练执行 + 监控 + 终止 + 日志提取

功能:
  1. SSH 连接远程 NPU 机器
  2. 通过 nohup 后台启动训练
  3. 轮询监控训练日志，检查当前步数
  4. 达到目标步数后，终止训练进程（kill）
  5. SCP 取回日志到本地
  6. 超时保护

用法:
  python remote_train.py \\
    --ssh-host 10.0.0.100 \\
    --ssh-port 30693 \\
    --ssh-user train-user \\
    --ssh-key /path/to/pem \\
    --train-cmd "bash tools/train.sh configs/... 8" \\
    --work-dir /home/train-user/your_project/ \\
    --log-dir /home/train-user/logs/ \\
    --target-steps 200 \\
    --local-log-dir ./logs/ \\
    --timeout 7200
"""

import argparse
import os
import re
import subprocess
import sys
import time
from datetime import datetime


# ─── SSH 工具函数 ───────────────────────────────────────────

def build_ssh_cmd(ssh_info):
    """构建 SSH 命令前缀"""
    parts = ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10"]
    if ssh_info.get("key"):
        parts.extend(["-i", ssh_info["key"]])
    if ssh_info.get("port", 22) != 22:
        parts.extend(["-p", str(ssh_info["port"])])
    parts.append(f"{ssh_info['user']}@{ssh_info['host']}")
    return parts


def build_scp_cmd(ssh_info, remote_path, local_path):
    """构建 SCP 命令"""
    parts = ["scp", "-o", "StrictHostKeyChecking=no"]
    if ssh_info.get("key"):
        parts.extend(["-i", ssh_info["key"]])
    if ssh_info.get("port", 22) != 22:
        parts.extend(["-P", str(ssh_info["port"])])
    parts.append(f"{ssh_info['user']}@{ssh_info['host']}:{remote_path}")
    parts.append(local_path)
    return parts


def ssh_exec(ssh_info, cmd, timeout=30):
    """执行远程 SSH 命令并返回输出"""
    ssh_cmd = build_ssh_cmd(ssh_info) + [cmd]
    try:
        result = subprocess.run(
            ssh_cmd, capture_output=True, text=True, timeout=timeout
        )
        return result.stdout.strip(), result.returncode
    except subprocess.TimeoutExpired:
        return "SSH command timed out", -1
    except Exception as e:
        return str(e), -1


def ssh_exec_background(ssh_info, cmd):
    """在远程后台执行命令（nohup），返回 PID"""
    # 使用 nohup 后台运行，重定向输出到日志
    import shlex
    background_cmd = f"nohup bash -c {shlex.quote(cmd)} > /dev/null 2>&1 & echo $!"
    ssh_cmd = build_ssh_cmd(ssh_info) + [background_cmd]
    try:
        result = subprocess.run(
            ssh_cmd, capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0 and result.stdout.strip().isdigit():
            return int(result.stdout.strip())
        return None
    except Exception:
        return None


# ─── 训练监控 ───────────────────────────────────────────────

def find_latest_log(ssh_info, log_dir):
    """在远程目录中找到最新的训练日志文件"""
    cmd = f"ls -t {log_dir}/*.log 2>/dev/null | head -1"
    output, rc = ssh_exec(ssh_info, cmd)
    if rc == 0 and output:
        return output
    return None


def get_current_step(ssh_info, log_file):
    """从训练日志中提取当前步数"""
    # mmengine 日志格式: "Epoch(train) [1][50/1000]  ..." 或类似
    # 也支持: "step 50" / "iter 50" 等格式
    cmd = f"tail -50 {log_file} 2>/dev/null"
    output, rc = ssh_exec(ssh_info, cmd)
    if rc != 0 or not output:
        return 0

    # 尝试多种步数格式
    patterns = [
        r'\[(\d+)\]\[(\d+)/\d+\]',   # mmengine: [epoch][step/total]
        r'step\s+(\d+)',              # step N
        r'iter\s+(\d+)',              # iter N
        r'Iter\s*\(\s*train\s*\)\s*\[(\d+)',  # mmengine alt
    ]

    max_step = 0
    for line in output.split('\n'):
        for pattern in patterns:
            m = re.search(pattern, line)
            if m:
                if pattern.startswith(r'\[(\d+)\]\[(\d+)/'):
                    step = int(m.group(2))
                else:
                    step = int(m.group(1))
                max_step = max(max_step, step)

    return max_step


def get_step_time(ssh_info, log_file, step):
    """从训练日志中提取指定步数的单步耗时"""
    cmd = f"grep -E 'step|iter|Epoch' {log_file} 2>/dev/null | tail -100"
    output, rc = ssh_exec(ssh_info, cmd)
    if rc != 0 or not output:
        return None

    # mmengine 日志中的 time 格式: "time: X.XX" 或 "eta: X.XX"
    patterns = [
        r'time:\s*([\d.]+)',
        r'step_time[=:]\s*([\d.]+)',
    ]

    for line in reversed(output.split('\n')):
        for pattern in patterns:
            m = re.search(pattern, line)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    continue

    return None


def kill_training(ssh_info, work_dir):
    """终止远程训练进程"""
    # 查找训练相关进程
    cmd = f"ps aux | grep -E 'train|train.py' | grep -v grep | grep '{work_dir}' | awk '{{print $2}}'"
    output, rc = ssh_exec(ssh_info, cmd)
    if rc == 0 and output:
        pids = output.strip().split('\n')
        for pid in pids:
            pid = pid.strip()
            if pid:
                kill_cmd = f"kill -9 {pid} 2>/dev/null"
                ssh_exec(ssh_info, kill_cmd)
                print(f"[INFO] 已终止进程 PID={pid}")
        return True
    return False


def check_loss_anomaly(ssh_info, log_file, baseline_loss=None):
    """检查 loss 是否异常（爆炸）"""
    cmd = f"tail -20 {log_file} 2>/dev/null"
    output, rc = ssh_exec(ssh_info, cmd)
    if rc != 0 or not output:
        return False, None

    # 提取最近的 loss 值
    patterns = [
        r'loss[=:]\s*([\d.eE+-]+)',
        r'loss\s+([\d.eE+-]+)',
    ]

    latest_loss = None
    for line in reversed(output.split('\n')):
        for pattern in patterns:
            m = re.search(pattern, line)
            if m:
                try:
                    latest_loss = float(m.group(1))
                    break
                except ValueError:
                    continue
        if latest_loss is not None:
            break

    if latest_loss is None:
        return False, None

    # 判断异常
    if latest_loss > 1e6 or (baseline_loss and latest_loss > baseline_loss * 100):
        return True, latest_loss

    return False, latest_loss


def check_oom(ssh_info, log_file):
    """检查是否出现 OOM 错误"""
    cmd = f"tail -50 {log_file} 2>/dev/null | grep -iE 'OutOfMemory|OOM|out of memory|memory error'"
    output, rc = ssh_exec(ssh_info, cmd)
    return rc == 0 and bool(output)


def check_stuck(ssh_info, log_file, timeout_seconds=300):
    """检查训练是否卡住（超过 timeout_seconds 无新日志）"""
    cmd = f"stat -c %Y {log_file} 2>/dev/null"
    output, rc = ssh_exec(ssh_info, cmd)
    if rc != 0 or not output:
        return False

    try:
        last_modified = int(output)
        now = int(time.time())
        return (now - last_modified) > timeout_seconds
    except ValueError:
        return False


# ─── 日志提取 ───────────────────────────────────────────────

def fetch_log(ssh_info, remote_log, local_dir):
    """从远程取回日志文件到本地"""
    os.makedirs(local_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    basename = os.path.basename(remote_log)
    local_file = os.path.join(local_dir, f"{timestamp}_{basename}")

    scp_cmd = build_scp_cmd(ssh_info, remote_log, local_file)
    try:
        result = subprocess.run(
            scp_cmd, capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0:
            file_size = os.path.getsize(local_file)
            print(f"[INFO] 取回日志: {local_file}")
            print(f"[INFO] 日志大小: {file_size / 1024 / 1024:.1f}MB")
            return local_file
        else:
            print(f"[WARN] SCP 失败: {result.stderr}")
            return None
    except Exception as e:
        print(f"[WARN] SCP 异常: {e}")
        return None


# ─── 主训练流程 ─────────────────────────────────────────────

def run_training(args):
    """执行完整的远程训练流程"""

    ssh_info = {
        "host": args.ssh_host,
        "port": args.ssh_port,
        "user": args.ssh_user,
        "key": args.ssh_key,
    }

    print(f"{'='*60}")
    print(f"  远程训练执行")
    print(f"{'='*60}")
    print(f"  SSH:        {ssh_info['user']}@{ssh_info['host']}:{ssh_info['port']}")
    print(f"  工作目录:   {args.work_dir}")
    print(f"  训练命令:   {args.train_cmd}")
    print(f"  日志目录:   {args.log_dir}")
    print(f"  目标步数:   {args.target_steps}")
    print(f"  超时:       {args.timeout}s")
    print(f"{'='*60}")

    # Step 1: 验证 SSH 连接
    print("\n[INFO] 验证 SSH 连接...")
    output, rc = ssh_exec(ssh_info, "echo 'SSH OK'")
    if rc != 0:
        print(f"[ERROR] SSH 连接失败: {output}")
        return None
    print("[INFO] SSH 连接成功")

    # Step 2: 验证工作目录
    print("[INFO] 验证工作目录...")
    output, rc = ssh_exec(ssh_info, f"ls -d {args.work_dir}")
    if rc != 0:
        print(f"[ERROR] 工作目录不存在: {args.work_dir}")
        return None
    print("[INFO] 工作目录存在")

    # Step 3: 检查是否有正在运行的训练
    print("[INFO] 检查是否有正在运行的训练...")
    cmd = f"ps aux | grep -E 'train|train.py' | grep -v grep | wc -l"
    output, rc = ssh_exec(ssh_info, cmd)
    if rc == 0 and output and int(output) > 0:
        print(f"[WARN] 发现 {output} 个训练进程正在运行")
        if not args.force:
            print("[ERROR] 请先终止已有训练，或使用 --force 强制继续")
            return None
        print("[WARN] --force 模式，继续启动...")

    # Step 4: 确保日志目录存在
    ssh_exec(ssh_info, f"mkdir -p {args.log_dir}")

    # Step 5: 启动训练
    print(f"\n[INFO] 启动训练...")
    full_cmd = f"cd {args.work_dir} && {args.train_cmd}"
    pid = ssh_exec_background(ssh_info, full_cmd)
    if pid:
        print(f"[INFO] 训练已启动，PID={pid}")
    else:
        print("[WARN] 无法获取 PID，但训练可能已启动")

    # Step 6: 等待日志文件出现
    print("[INFO] 等待训练日志出现...")
    log_file = None
    for i in range(30):  # 最多等 60 秒
        time.sleep(2)
        log_file = find_latest_log(ssh_info, args.log_dir)
        if log_file:
            print(f"[INFO] 找到日志: {log_file}")
            break
    if not log_file:
        print("[ERROR] 60 秒内未找到训练日志")
        return None

    # Step 7: 监控训练进度
    print(f"\n[INFO] 开始监控训练进度（目标: {args.target_steps} 步）...")
    start_time = time.time()
    last_report_step = -1
    report_interval = max(1, args.target_steps // 20)  # 大约报告 20 次

    while True:
        elapsed = time.time() - start_time

        # 超时检查
        if elapsed > args.timeout:
            print(f"\n[ERROR] 训练超时（{elapsed:.0f}s > {args.timeout}s）")
            kill_training(ssh_info, args.work_dir)
            return None

        # 获取当前步数
        current_step = get_current_step(ssh_info, log_file)

        # 检查异常
        is_anomalous, loss_val = check_loss_anomaly(ssh_info, log_file)
        if is_anomalous:
            print(f"\n[ERROR] Loss 异常! loss={loss_val}")
            print("[INFO] 终止训练...")
            kill_training(ssh_info, args.work_dir)
            return None

        if check_oom(ssh_info, log_file):
            print(f"\n[ERROR] OOM 错误!")
            print("[INFO] 终止训练...")
            kill_training(ssh_info, args.work_dir)
            return None

        if check_stuck(ssh_info, log_file):
            print(f"\n[ERROR] 训练卡住（5 分钟无新日志）")
            print("[INFO] 终止训练...")
            kill_training(ssh_info, args.work_dir)
            return None

        # 报告进度
        if current_step != last_report_step and current_step % report_interval == 0:
            step_time = get_step_time(ssh_info, log_file, current_step)
            time_str = f", time={step_time:.2f}s" if step_time else ""
            if current_step <= 10:
                phase = "(预热中)"
            elif current_step >= args.target_steps:
                phase = "(完成)"
            else:
                phase = ""
            print(f"[INFO] Step {current_step}/{args.target_steps}{time_str} {phase}")
            last_report_step = current_step

        # 检查是否达到目标步数
        if current_step >= args.target_steps:
            print(f"\n[INFO] 达到目标步数 {args.target_steps}!")
            break

        time.sleep(5)  # 每 5 秒检查一次

    # Step 8: 终止训练
    print("[INFO] 终止训练进程...")
    kill_training(ssh_info, args.work_dir)
    time.sleep(2)

    # Step 9: 取回日志
    print("\n[INFO] 取回训练日志...")
    local_log = fetch_log(ssh_info, log_file, args.local_log_dir)

    # Step 10: 输出摘要
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  训练完成!")
    print(f"  目标步数: {args.target_steps}")
    print(f"  实际耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    if local_log:
        print(f"  本地日志: {local_log}")
    print(f"{'='*60}")

    return local_log


def main():
    parser = argparse.ArgumentParser(
        description="SSH 远程训练执行 + 监控 + 终止 + 日志提取"
    )
    parser.add_argument("--ssh-host", required=True, help="SSH 主机地址")
    parser.add_argument("--ssh-port", type=int, default=22, help="SSH 端口")
    parser.add_argument("--ssh-user", required=True, help="SSH 用户名")
    parser.add_argument("--ssh-key", default=None, help="SSH 私钥文件路径")
    parser.add_argument("--train-cmd", required=True, help="训练启动命令")
    parser.add_argument("--work-dir", required=True, help="远程工作目录")
    parser.add_argument("--log-dir", required=True, help="远程日志目录")
    parser.add_argument("--target-steps", type=int, default=200, help="目标训练步数")
    parser.add_argument("--local-log-dir", default="./logs/", help="本地日志存放目录")
    parser.add_argument("--timeout", type=int, default=7200, help="超时时间（秒）")
    parser.add_argument("--force", action="store_true", help="强制启动（忽略已有训练进程）")

    # 单独的 kill 模式
    parser.add_argument("--kill-only", action="store_true", help="仅终止训练，不启动新训练")
    parser.add_argument("--fetch-log-only", metavar="REMOTE_LOG", help="仅取回指定日志")

    args = parser.parse_args()

    ssh_info = {
        "host": args.ssh_host,
        "port": args.ssh_port,
        "user": args.ssh_user,
        "key": args.ssh_key,
    }

    # kill-only 模式
    if args.kill_only:
        print("[INFO] 终止训练模式")
        success = kill_training(ssh_info, args.work_dir)
        if success:
            print("[INFO] 训练已终止")
        else:
            print("[WARN] 未找到训练进程")
        return

    # fetch-log-only 模式
    if args.fetch_log_only:
        print(f"[INFO] 取回日志模式: {args.fetch_log_only}")
        local_log = fetch_log(ssh_info, args.fetch_log_only, args.local_log_dir)
        if local_log:
            print(f"[INFO] 日志已保存到: {local_log}")
        else:
            print("[ERROR] 日志取回失败")
        return

    # 正常训练模式
    result = run_training(args)
    if result:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
