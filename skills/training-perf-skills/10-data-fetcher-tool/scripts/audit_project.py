#!/usr/bin/env python3
"""Audit a training project for "download-then-train" coupling.

The output is a retrofit checklist, not a lint gate: every finding points at a
file/line and names the fetcher call that should replace it. Exit code is 0
unless ``--strict`` is given and blocking findings exist.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Dict, List

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".mypy_cache", ".pytest_cache"}

PATTERNS = {
    "payload_read": [
        (r"\bcv2\.imread\s*\(", "图像本地直读"),
        (r"\bImage\.open\s*\(", "图像本地直读"),
        (r"\bnp\.load\s*\(", "数组本地直读"),
        (r"\bpickle\.load\s*\(", "pickle 本地直读"),
        (r"\blmdb\.open\s*\(", "LMDB 本地直读"),
        (r'(?<![\w.])open\s*\(\s*[^)]*(jpg|png|pkl|npy|bin|lmdb)', "数据本体本地读"),
    ],
    "predownload": [
        (r"\bobsutil\b", "obsutil 预下载"),
        (r"\bshutil\.copytree\s*\(", "目录整体拷贝"),
        (r"\brequests\.get\s*\(", "HTTP 预下载"),
        (r"\burlretrieve\s*\(", "HTTP 预下载"),
        (r"\bdownload\w*\s*\(", "下载函数"),
    ],
    "credentials": [
        (r"(?i)\b(access_key|secret_key|ak|sk)\s*[:=]\s*['\"][A-Za-z0-9/+]{8,}", "疑似硬编码凭据"),
        (r"(?i)\bAKLT[A-Za-z0-9+/=]{10,}", "疑似 OBS AK"),
        (r"(?i)\bTmpF[A-Za-z0-9+/=]{10,}", "疑似编码后的 SK"),
    ],
    "hardcoded_path": [
        (r"['\"]/mnt/[^'\"]+['\"]", "硬编码 /mnt 路径"),
        (r"['\"]/data/[^'\"]+['\"]", "硬编码 /data 路径"),
        (r"['\"]/tmp/cache[^'\"]*['\"]", "硬编码 /tmp 缓存"),
    ],
    "distributed": [
        (r"\bget_rank\s*\(", "rank 判断"),
        (r"\bdist\.barrier\s*\(", "多卡同步"),
        (r"\bDistributedSampler\b", "分布式采样"),
    ],
}


def iter_py_files(root: Path):
    for path in root.rglob("*.py"):
        parts = path.parts
        if any(part in SKIP_DIRS for part in parts):
            continue
        rel = path.relative_to(root)
        # Only skip generated top-level data/report trees; a package named
        # ``data`` inside the source (e.g. drive_demo/data) must be scanned.
        if rel.parts and rel.parts[0] in {"data", "reports", "outputs", "output"}:
            continue
        yield path


def dataset_classes(tree: ast.AST) -> List[str]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases.append(base.id)
                elif isinstance(base, ast.Attribute):
                    bases.append(base.attr)
            if any("Dataset" in b or "DataLoader" in b for b in bases):
                out.append(node.name)
    return out


def mask_secret(code: str) -> str:
    """Never propagate a credential value into the audit report."""
    return re.sub(r"(['\"])[A-Za-z0-9+/=_\-]{8,}(['\"])", r"\1***\2", code)


def scan(root: Path) -> Dict:
    findings = []
    for path in iter_py_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = text.splitlines()
        for category, rules in PATTERNS.items():
            for pattern, label in rules:
                regex = re.compile(pattern)
                for lineno, line in enumerate(lines, 1):
                    if regex.search(line):
                        code = line.strip()[:160]
                        if category == "credentials":
                            code = mask_secret(code)
                        findings.append(
                            {
                                "category": category,
                                "label": label,
                                "file": rel,
                                "line": lineno,
                                "code": code,
                            }
                        )
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        if tree is not None:
            for cls in dataset_classes(tree):
                findings.append(
                    {
                        "category": "dataset_class",
                        "label": f"Dataset 类：{cls}",
                        "file": rel,
                        "line": 1,
                        "code": "",
                    }
                )
    return {"root": str(root), "findings": findings}


def render_markdown(result: Dict) -> str:
    findings = result["findings"]
    by_cat: Dict[str, List[Dict]] = {}
    for item in findings:
        by_cat.setdefault(item["category"], []).append(item)
    lines = [
        "# 边拉边取改造审计报告",
        "",
        f"扫描目录：`{result['root']}`",
        f"发现：{len(findings)} 条",
        "",
        "## 结论",
        "",
    ]
    blocking = [f for f in findings if f["category"] in ("payload_read", "predownload", "credentials")]
    lines.append(f"- 阻塞项（本地直读/预下载/凭据）：{len(blocking)}")
    lines.append(f"- 需配置化（硬编码路径）：{len(by_cat.get('hardcoded_path', []))}")
    lines.append("")
    titles = {
        "dataset_class": "Dataset 入口",
        "predownload": "预下载耦合",
        "payload_read": "数据本体本地直读",
        "credentials": "凭据硬编码",
        "hardcoded_path": "硬编码路径",
        "distributed": "分布式相关",
    }
    for cat in ["dataset_class", "predownload", "payload_read", "credentials", "hardcoded_path", "distributed"]:
        items = by_cat.get(cat, [])
        if not items:
            continue
        lines += [f"## {titles.get(cat, cat)}（{len(items)}）", "", "| 文件:行 | 说明 | 代码 |", "| --- | --- | --- |"]
        seen = set()
        for item in items:
            key = (item["file"], item["line"], item["label"])
            if key in seen:
                continue
            seen.add(key)
            code = item["code"].replace("|", "\\|")
            lines.append(f"| `{item['file']}:{item['line']}` | {item['label']} | `{code}` |")
        lines.append("")
    lines += [
        "## 改造动作",
        "",
        "1. 预下载入口改为 `data_fetcher.fetch_frame_data`，只保留 ann_file/索引的小对象；",
        "2. `__getitem__`/`prepare_data` 中的本地直读替换为按列拉取；",
        "3. 凭据迁出到仓库外 secrets 文件（600），代码只保留路径；",
        "4. 缓存路径、cloud_identifier 全部配置化，保留 LOCAL 后端用于离线回归；",
        "5. 跑 `scripts/verify_edge_fetch.py` 验收，见 `05-test-and-acceptance.md`。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--out", default="audit.md")
    parser.add_argument("--json", default="audit.json")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    root = Path(args.repo).resolve()
    if not root.exists():
        raise SystemExit(f"repo not found: {root}")
    result = scan(root)
    out = Path(args.out)
    out.write_text(render_markdown(result), encoding="utf-8")
    Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"findings={len(result['findings'])} -> {out}")
    if args.strict:
        blocking = [f for f in result["findings"] if f["category"] in ("payload_read", "predownload", "credentials")]
        return 1 if blocking else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
