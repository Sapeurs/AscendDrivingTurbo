"""逐条评测明细读取：从 evalscope 输出目录组装 题目/参考答案/模型输出/评测过程/判定。

数据来源（best-effort，任一缺失时对应字段降级）：
    predictions/<model>/<tag>[_subset].jsonl  每行: {index, messages, model_output, ...}
    reviews/<model>/<tag>[_subset].jsonl      每行: {index, target, sample_score: {score: {...}}, ...}

字段映射：
    question             ← messages 中 role=user 的 content 拼接
    reference            ← review 行顶层 target（规则评分数据集的参考答案）
    model_output         ← model_output.choices[0].message.content（str / 内容列表两态）
    success              ← model_output.error 是否为空
    judge_output         ← score.explanation + judge_summary（规则类数据集常为空）
    extracted_prediction ← score.extracted_prediction
    correct              ← score.value 主分数（≥0.999 对 / ≤0.001 错 / 其余 None=未记录）

多模型任务展示所有模型的明细行（按预测文件顺序），多 subset 合并展示。
"""
import json
from pathlib import Path
from typing import Any

from .registry import tag_files


def read_items(task, eval_name: str, offset: int = 0, limit: int = 50, correct: str = "all", subset: str = "") -> dict:
    """读取某评测集的逐条明细，支持按判定/子集筛选与分页。

    correct: all | correct | incorrect | unrecorded
    subset: 空字符串表示全部子集
    返回 {total, items, stats, subsets, has_judge, has_details, message}。
    """
    out_dir = Path(task.output_path or "")
    if not task.output_path or not out_dir.is_dir():
        return _empty("该任务没有输出目录（任务未产生产物）")

    pred_dir_root = out_dir / "predictions"
    if not pred_dir_root.is_dir():
        return _empty(f"未找到 {eval_name} 的预测文件（任务可能未执行到推理阶段）")

    pred_files: list[Path] = []
    for model_dir in sorted(p for p in pred_dir_root.iterdir() if p.is_dir()):
        pred_files.extend(sorted(tag_files(model_dir, eval_name)))
    if not pred_files:
        return _empty(f"未找到 {eval_name} 的预测文件（任务可能未执行到推理阶段）")

    items: list[dict] = []
    has_review = False
    subsets_set = set()
    for pred_path in pred_files:
        model = pred_path.parent.name
        # 从文件名提取子集名：erqa_Trajectory Reasoning.jsonl → Trajectory Reasoning
        fname = pred_path.stem  # erqa_Trajectory Reasoning
        sname = fname[len(eval_name) + 1:] if fname.startswith(eval_name + "_") else ""
        subsets_set.add(sname) if sname else subsets_set.add("全部")
        # 对应 review 文件
        rev_path = out_dir / "reviews" / model / pred_path.name
        rev_map = _load_review_map(rev_path)
        if rev_map:
            has_review = True
        with open(pred_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                idx = obj.get("index")
                rev = rev_map.get(idx) or {}
                score = _score_of(rev)
                output_text, ok = _model_output(obj.get("model_output"))
                items.append({
                    "id": idx,
                    "subset": sname,
                    "question": _question(obj.get("messages")),
                    "images": _question_images(obj.get("messages")),
                    "reference": _reference(rev.get("target")),
                    "model_output": output_text,
                    "success": ok,
                    "judge_output": _judge_text(score),
                    "extracted_prediction": _to_text(score.get("extracted_prediction")),
                    "correct": _correct_of(score),
                })

    # 按子集筛选
    if subset:
        items = [x for x in items if x["subset"] == subset]

    # 判定统计（基于当前子集筛选后的 items，不受判定筛选影响）
    stats = {
        "total": len(items),
        "correct": sum(1 for x in items if x["correct"] is True),
        "incorrect": sum(1 for x in items if x["correct"] is False),
        "unrecorded": sum(1 for x in items if x["correct"] is None),
    }

    # 按判定筛选
    if correct == "correct":
        items = [x for x in items if x["correct"] is True]
    elif correct == "incorrect":
        items = [x for x in items if x["correct"] is False]
    elif correct == "unrecorded":
        items = [x for x in items if x["correct"] is None]

    total = len(items)
    return {
        "total": total,
        "items": items[offset: offset + limit],
        "stats": stats,
        "subsets": sorted(subsets_set),
        "has_judge": any(x["judge_output"] for x in items),
        "has_details": has_review,
        "message": "" if total else "当前筛选条件下没有记录",
    }


def _empty(message: str) -> dict:
    return {
        "total": 0, "items": [],
        "stats": {"total": 0, "correct": 0, "incorrect": 0, "unrecorded": 0},
        "has_judge": False, "has_details": False, "message": message,
    }


# --------------------------------------------------------------- 字段提取
def _load_review_map(path: Path) -> dict:
    """读取 review JSONL → {index: 行对象}。"""
    m: dict = {}
    if not path.exists():
        return m
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                m[obj.get("index")] = obj
    except OSError:
        pass  # Windows 句柄瞬态占用：降级为无 review
    return m


def _score_of(review: dict) -> dict:
    """宽容提取评分对象：sample_score.score 优先，其次顶层 score。"""
    ss = review.get("sample_score") or {}
    s = ss.get("score") if isinstance(ss, dict) else None
    if not isinstance(s, dict):
        s = review.get("score")
    return s if isinstance(s, dict) else {}


def _primary_value(score: dict):
    """取主分数：value 为 dict 时取第一个键的值（evalscope 约定第一个键为主指标）。"""
    v = score.get("value")
    if isinstance(v, dict):
        for x in v.values():
            try:
                return float(x)
            except (TypeError, ValueError):
                continue
        return None
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _correct_of(score: dict):
    v = _primary_value(score)
    if v is None:
        return None
    if v >= 0.999:
        return True
    if v <= 0.001:
        return False
    return None


def _judge_text(score: dict) -> str:
    parts = []
    exp = score.get("explanation")
    if exp:
        parts.append(_to_text(exp))
    js = score.get("judge_summary")
    if js:
        parts.append(_to_text(js))
    return "\n\n".join(parts)


def _question(messages) -> str:
    """messages 中 user 轮 content 拼接为题目文本（system 轮如 fewshot 说明不展示）。"""
    if not messages:
        return ""
    if isinstance(messages, str):
        return messages
    if not isinstance(messages, list):
        return _to_text(messages)
    parts = []
    for m in messages:
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "user":
            parts.append(_content_text(m.get("content")))
    return "\n\n".join(x for x in parts if x)


def _question_images(messages) -> list:
    """messages 中 user 轩的图片 URL 列表。"""
    images = []
    if not messages or not isinstance(messages, list):
        return images
    for m in messages:
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "user":
            images.extend(_content_images(m.get("content")))
    return images


def _model_output(mo) -> tuple[str, bool]:
    """解析 model_output → (输出文本, success)。error 非空时展示错误信息。"""
    if not isinstance(mo, dict):
        return "", False
    ok = mo.get("error") is None
    err = mo.get("error")
    if err:
        return _to_text(err), False
    choices = mo.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        return _content_text(msg.get("content")), ok
    return "", ok


def _reference(target) -> str:
    """参考答案：str 原样，list 用 ' / ' 拼接。"""
    if target is None:
        return ""
    if isinstance(target, list):
        return " / ".join(_to_text(t) for t in target)
    return _to_text(target)


def _content_text(content) -> str:
    """OpenAI content 两态：str 直接返回；内容块列表拼接 text 项（跳过图片）。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict):
                ctype = c.get("type", "")
                if ctype in ("image", "image_url"):
                    continue
                parts.append(_to_text(c.get("text") or c.get("content")))
            else:
                parts.append(_to_text(c))
        return "".join(parts)
    return _to_text(content)


def _content_images(content) -> list:
    """从 content 中提取所有图片 URL（base64 data URI 或文件路径）。

    支持两种格式：
      OpenAI 标准: {"type": "image_url", "image_url": {"url": "..."}}
      evalscope:   {"type": "image", "image": "..."}
    """
    images = []
    if not isinstance(content, list):
        return images
    for c in content:
        if not isinstance(c, dict):
            continue
        ctype = c.get("type", "")
        if ctype == "image_url":
            iu = c.get("image_url")
            if isinstance(iu, dict):
                url = iu.get("url", "")
            elif isinstance(iu, str):
                url = iu
            else:
                url = ""
        elif ctype == "image":
            url = c.get("image", "")
        else:
            url = ""
        if url:
            images.append(url)
    return images


def _to_text(value: Any) -> str:
    """任意值 → 可展示文本（None→空串，非字符串 JSON 序列化）。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)
