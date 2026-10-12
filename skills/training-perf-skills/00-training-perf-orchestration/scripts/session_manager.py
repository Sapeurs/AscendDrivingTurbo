#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Session Manager - 调优会话缓存管理

管理跨 Skill 共享的会话参数（SSH 信息、代码路径、训练命令等），
避免在全流程调优中反复询问用户。

用法:
  python session_manager.py show                          # 查看当前会话
  python session_manager.py init                          # 初始化新会话
  python session_manager.py update --field ssh.host --value 10.0.0.100
  python session_manager.py update --field training.target_steps --value 500
  python session_manager.py complete --stage 1 --step-time 9.25
  python session_manager.py reset                         # 清空会话
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta


DEFAULT_SESSION_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    ".tuning_session.json"
)

SESSION_EXPIRY_DAYS = 7


def empty_session():
    """Create an empty session template"""
    now = datetime.now().isoformat(timespec="seconds")
    return {
        "session_id": f"tuning_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "created_at": now,
        "updated_at": now,
        "ssh": {
            "host": "",
            "port": 22,
            "user": "",
            "key_file": ""
        },
        "remote": {
            "code_path": "",
            "log_path": "",
            "python_env": ""
        },
        "training": {
            "train_cmd": "",
            "machine_count": 1,
            "npus_per_machine": 8,
            "target_steps": 200,
            "stat_range": "11~200",
            "model_type": ""
        },
        "stages_completed": [],
        "current_stage": 0,
        "baselines": {
            "stage0_step_time": None,
            "stage1_step_time": None,
            "stage2_step_time": None,
            "stage3_step_time": None,
            "stage4_step_time": None,
            "stage5_step_time": None,
            "stage6_step_time": None
        }
    }


def load_session(session_file):
    """Load session from file"""
    if not os.path.isfile(session_file):
        return None
    with open(session_file, "r", encoding="utf-8") as f:
        return json.load(f)


def save_session(session, session_file):
    """Save session to file"""
    session["updated_at"] = datetime.now().isoformat(timespec="seconds")
    os.makedirs(os.path.dirname(session_file) or ".", exist_ok=True)
    with open(session_file, "w", encoding="utf-8") as f:
        json.dump(session, f, ensure_ascii=False, indent=2)


def is_fresh(session):
    """Check if session is less than SESSION_EXPIRY_DAYS old"""
    if not session or "updated_at" not in session:
        return False
    try:
        updated = datetime.fromisoformat(session["updated_at"])
        return datetime.now() - updated < timedelta(days=SESSION_EXPIRY_DAYS)
    except (ValueError, TypeError):
        return False


def get_nested(d, key_path):
    """Get nested value by dot-separated key path"""
    keys = key_path.split(".")
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return None
    return d


def set_nested(d, key_path, value):
    """Set nested value by dot-separated key path"""
    keys = key_path.split(".")
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    # Try to convert to appropriate type
    if value.isdigit():
        value = int(value)
    elif value.replace(".", "", 1).isdigit():
        value = float(value)
    d[keys[-1]] = value


def show_session(session):
    """Display session in a readable format"""
    if not session:
        print("[No session found]")
        return

    print(f"Session: {session.get('session_id', 'unknown')}")
    print(f"Created: {session.get('created_at', 'unknown')}")
    print(f"Updated: {session.get('updated_at', 'unknown')}")
    fresh = is_fresh(session)
    print(f"Status:  {'Active' if fresh else 'Expired (>7 days)'}")
    print()

    ssh = session.get("ssh", {})
    if any(ssh.values()):
        print(f"SSH:")
        print(f"  Host:    {ssh.get('host', '-')}")
        print(f"  Port:    {ssh.get('port', '-')}")
        print(f"  User:    {ssh.get('user', '-')}")
        print(f"  Key:     {ssh.get('key_file', '-')}")
        print()

    remote = session.get("remote", {})
    if any(remote.values()):
        print(f"Remote:")
        print(f"  Code:    {remote.get('code_path', '-')}")
        print(f"  Logs:    {remote.get('log_path', '-')}")
        print(f"  Env:     {remote.get('python_env', '-')}")
        print()

    training = session.get("training", {})
    if any(training.values()):
        print(f"Training:")
        print(f"  Command: {training.get('train_cmd', '-')}")
        print(f"  Machines: {training.get('machine_count', '-')}")
        print(f"  NPU/machine: {training.get('npus_per_machine', '-')}")
        print(f"  Steps:   {training.get('target_steps', '-')}")
        print(f"  Stat:    {training.get('stat_range', '-')}")
        print(f"  Model:   {training.get('model_type', '-')}")
        print()

    completed = session.get("stages_completed", [])
    current = session.get("current_stage", 0)
    print(f"Progress: Stage {current} (completed: {completed if completed else 'none'})")

    baselines = session.get("baselines", {})
    non_null = {k: v for k, v in baselines.items() if v is not None}
    if non_null:
        print(f"Baselines:")
        for k, v in non_null.items():
            print(f"  {k}: {v}s")


def cmd_show(args):
    session = load_session(args.session_file)
    show_session(session)


def cmd_init(args):
    session = empty_session()
    save_session(session, args.session_file)
    print(f"New session created: {session['session_id']}")
    print(f"Saved to: {args.session_file}")


def cmd_update(args):
    session = load_session(args.session_file)
    if not session:
        session = empty_session()

    set_nested(session, args.field, args.value)
    save_session(session, args.session_file)
    print(f"Updated: {args.field} = {args.value}")


def cmd_complete(args):
    session = load_session(args.session_file)
    if not session:
        print("ERROR: No session found. Run 'init' first.")
        sys.exit(1)

    stage = args.stage
    if stage not in session["stages_completed"]:
        session["stages_completed"].append(stage)
        session["stages_completed"].sort()
    session["current_stage"] = stage + 1

    if args.step_time is not None:
        key = f"stage{stage}_step_time"
        session["baselines"][key] = args.step_time

    save_session(session, args.session_file)
    print(f"Stage {stage} marked as completed")
    if args.step_time is not None:
        print(f"  step_time: {args.step_time}s")
    print(f"  Next stage: {session['current_stage']}")


def cmd_reset(args):
    if os.path.isfile(args.session_file):
        os.remove(args.session_file)
        print(f"Session cleared: {args.session_file}")
    else:
        print("No session file found")


def cmd_export_ssh(args):
    """Export SSH command fragment for use by atomic skills"""
    session = load_session(args.session_file)
    if not session:
        print("ERROR: No session found")
        sys.exit(1)

    ssh = session.get("ssh", {})
    host = ssh.get("host", "")
    port = ssh.get("port", 22)
    user = ssh.get("user", "")
    key = ssh.get("key_file", "")

    if not host:
        print("ERROR: SSH host not set")
        sys.exit(1)

    parts = []
    if key:
        parts.append(f"-i {key}")
    if port != 22:
        parts.append(f"-p {port}")
    parts.append(f"{user}@{host}")

    print(" ".join(parts))


def cmd_context(args):
    """Export full context string for passing to atomic skills"""
    session = load_session(args.session_file)
    if not session:
        print("ERROR: No session found")
        sys.exit(1)

    ssh = session.get("ssh", {})
    remote = session.get("remote", {})
    training = session.get("training", {})
    baselines = session.get("baselines", {})

    lines = []
    if ssh.get("host"):
        lines.append(f"SSH: {ssh.get('user', '')}@{ssh['host']}:{ssh.get('port', 22)}")
        if ssh.get("key_file"):
            lines.append(f"PEM: {ssh['key_file']}")
    if remote.get("code_path"):
        lines.append(f"Code: {remote['code_path']}")
    if remote.get("log_path"):
        lines.append(f"Logs: {remote['log_path']}")
    if training.get("train_cmd"):
        lines.append(f"Train: {training['train_cmd']}")
    if training.get("machine_count"):
        lines.append(f"Machines: {training['machine_count']}")
    if training.get("target_steps"):
        lines.append(f"Steps: {training['target_steps']}")
    if training.get("stat_range"):
        lines.append(f"Stat range: {training['stat_range']}")

    # Add latest baseline
    completed = session.get("stages_completed", [])
    if completed:
        last = max(completed)
        key = f"stage{last}_step_time"
        bt = baselines.get(key)
        if bt:
            lines.append(f"Baseline (after Stage {last}): {bt}s")

    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Tuning Session Manager")
    parser.add_argument(
        "--session-file", "-f",
        default=DEFAULT_SESSION_FILE,
        help="Session file path (default: workdir/.tuning_session.json)"
    )
    subparsers = parser.add_subparsers(dest="command")

    # show
    subparsers.add_parser("show", help="Show current session")

    # init
    subparsers.add_parser("init", help="Initialize new session")

    # update
    p_update = subparsers.add_parser("update", help="Update a field")
    p_update.add_argument("--field", required=True, help="Dot-separated field path (e.g. ssh.host)")
    p_update.add_argument("--value", required=True, help="New value")

    # complete
    p_complete = subparsers.add_parser("complete", help="Mark stage as completed")
    p_complete.add_argument("--stage", type=int, required=True, help="Stage number (1-5)")
    p_complete.add_argument("--step-time", type=float, default=None, help="Step time after this stage")

    # reset
    subparsers.add_parser("reset", help="Clear session")

    # export-ssh
    subparsers.add_parser("export-ssh", help="Export SSH command fragment")

    # context
    subparsers.add_parser("context", help="Export full context for atomic skills")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    commands = {
        "show": cmd_show,
        "init": cmd_init,
        "update": cmd_update,
        "complete": cmd_complete,
        "reset": cmd_reset,
        "export-ssh": cmd_export_ssh,
        "context": cmd_context,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
