"""Adapted from alibaba/aacr-bench 93c953cb, evaluation/{evaluate,judge}.py.
See LICENSE-AACR. Only the OCR file-level path is retained. The request builder
and response parser are separated from transport, and the matcher is injected.
"""
from __future__ import annotations

from collections import defaultdict
import asyncio
import json
import re
from typing import Any, Dict, List, Optional

from aacr_schema import ReviewInstance


def _normalize_line_range(
    from_line: Optional[int], to_line: Optional[int]
) -> Dict[str, Optional[int]]:
    if from_line is None and to_line is None:
        return {"from_line": None, "to_line": None}
    if from_line is None:
        from_line = to_line
    if to_line is None:
        to_line = from_line
    if from_line > to_line:
        from_line, to_line = to_line, from_line
    return {"from_line": from_line, "to_line": to_line}


def build_reference_comments(instance: ReviewInstance) -> List[Dict[str, Any]]:
    """标准参考评论 -> judge 模块需要的比对格式。"""
    comments = []
    for ref in instance.reference_comments:
        line_range = _normalize_line_range(ref.start_line, ref.end_line)
        comments.append(
            {
                "note": ref.text,
                "path": ref.path,
                "side": ref.side,
                "from_line": line_range["from_line"],
                "to_line": line_range["to_line"],
            }
        )
    return comments


def build_target_comments_from_ocr(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """OCR 结果 review.comments -> 待评测评论；start_line/end_line 直接用。"""
    review = result.get("review")
    if not isinstance(review, dict):
        return []
    comments = []
    for finding in review.get("comments", []) or []:
        if not isinstance(finding, dict):
            continue
        note = (finding.get("content") or "").strip()
        if not note:
            continue
        line_range = _normalize_line_range(finding.get("start_line"), finding.get("end_line"))
        comments.append(
            {
                "note": note,
                "path": finding.get("path", ""),
                # 这三个评审系统均面向 diff 右侧（新代码）进行评审，side 硬编码为 "right"
                "side": "right",
                "from_line": line_range["from_line"],
                "to_line": line_range["to_line"],
            }
        )
    return comments


def _normalize_path(path: str) -> str:
    """归一化路径，统一分隔符为 /。"""
    if not path:
        return ""
    return path.replace("\\/", "/").replace("\\", "/")


def _strip_thinking_tags(text: str) -> str:
    """去除评论中的思考过程标签（如 <details>...</details>）。"""
    if not text:
        return ""
    cleaned = re.sub(r"<details>.*?</details>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def request_params(gen_note, gen_lines, ref_notes, ref_lines, file_path):
    numbered_refs = "\n".join(
        f"{i + 1}. [L{ref_lines[i]}] {note}" for i, note in enumerate(ref_notes)
    )

    prompt = f"""
-Role-

You are an expert code reviewer comparing review comments for semantic equivalence.

-Task-

Given a Generated Comment and a numbered list of Reference Comments (all from the same file: {file_path}), determine which Reference Comments express the same concern or suggestion as the Generated Comment.

Focus solely on semantic equivalence of the underlying issue — ignore differences in wording, tone, formatting, or exact line numbers. If the Generated Comment addresses the same core problem as a Reference Comment, include that Reference Comment's number.

-Generated Comment-
[L{gen_lines}] {gen_note}

-Reference Comments-
{numbered_refs}

-Output-

For each Reference Comment, briefly state whether it matches and why (one line each).
Then return a JSON array of matched numbers on the LAST line. If none match, return [].

Example:
1. Match — both flag the uninitialized variable risk
2. No match — ref discusses naming, generated discusses null check
3. Match — same concern about missing error handling

[1, 3]

Your answer:
"""

    return dict(
        model="qwen3.8-max",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=3000,
        top_p=0.95,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def parse_response(result_text, ref_notes):
    matches = re.findall(r"\[[\d,\s]*\]", result_text)
    if matches:
        indices = json.loads(matches[-1])
        valid_indices = [
            i
            for i in indices
            if isinstance(i, int) and 1 <= i <= len(ref_notes)
        ]
        return {"matched": valid_indices, "reason": result_text}
    return {"matched": [], "reason": result_text}


async def evaluate_file_level_semantics(
    reference_comments: List[Dict[str, Any]],
    generated_comments: List[Dict[str, Any]],
    match_llm_file_level,
) -> tuple[int, int, List[Dict[str, Any]]]:
    """文件级语义匹配通道（当前默认指标体系）。

    按文件路径分组，每条生成评论打包同文件全部参考评论调用一次裁判模型判断
    覆盖关系，支持一对多（一条生成评论可覆盖多条参考评论）。原地写入参考评论
    的 file_semantic_match 字段。

    Returns:
        (被覆盖的参考评论总数（去重）, 命中未被覆盖 GT 的生成评论数,
        生成评论命中记录列表)。每条记录包含 note / path / from_line / to_line /
        matched_gt_indices / judge_reason / hit_new_gt，matched_gt_indices 指向
        reference_comments 的下标；hit_new_gt 为 False 表示其命中的 GT 已全部被
        此前（按生成顺序）的评论覆盖，属重复命中，不计入第二个返回值。落在无参考
        评论文件下的生成评论也会记录（matched_gt_indices 为空，不调用裁判模型）；
        无 note 或无 path 的生成评论不参与评测也不记录。
    """
    ref_by_path: Dict[str, List] = defaultdict(list)
    for idx, ref in enumerate(reference_comments):
        if not isinstance(ref, dict):
            continue
        ref_note = ref.get("note", "")
        if not ref_note:
            continue
        ref_note_cleaned = _strip_thinking_tags(ref_note)
        if not ref_note_cleaned:
            continue
        path = _normalize_path(ref.get("path", ""))
        if not path:
            continue
        from_line = ref.get("from_line")
        to_line = ref.get("to_line")
        line_str = f"{from_line}-{to_line}" if from_line and to_line else "?"
        ref_by_path[path].append((idx, ref_note_cleaned, line_str))

    gen_by_path: Dict[str, List] = defaultdict(list)
    for gen in generated_comments:
        if not isinstance(gen, dict):
            continue
        gen_note = gen.get("note", "")
        if not gen_note:
            continue
        gen_note_cleaned = _strip_thinking_tags(gen_note)
        if not gen_note_cleaned:
            continue
        path = _normalize_path(gen.get("path", ""))
        if not path:
            continue
        from_line = gen.get("from_line")
        to_line = gen.get("to_line")
        line_str = f"{from_line}-{to_line}" if from_line and to_line else "?"
        gen_by_path[path].append(
            {
                "note_cleaned": gen_note_cleaned,
                "line_str": line_str,
                "record": {
                    "note": gen_note,
                    "path": path,
                    "from_line": from_line,
                    "to_line": to_line,
                    "matched_gt_indices": [],
                    "judge_reason": "",
                },
            }
        )

    matched_ref_indices: set = set()

    async def _file_level_task(entry: Dict[str, Any], ref_list: List, path: str):
        result = await match_llm_file_level(
            entry["note_cleaned"],
            entry["line_str"],
            [note for _, note, _ in ref_list],
            [lines for _, _, lines in ref_list],
            path,
        )
        # LLM 返回的编号是 ref_list 内的 1-based 序号，映射回 reference_comments 下标
        matched = [ref_list[num - 1][0] for num in result["matched"]]
        return entry["record"], matched, str(result.get("reason", ""))

    tasks = []
    for path, ref_list in ref_by_path.items():
        for entry in gen_by_path.get(path, []):
            tasks.append(_file_level_task(entry, ref_list, path))

    for record, matched, reason in await asyncio.gather(*tasks):
        record["matched_gt_indices"] = matched
        record["judge_reason"] = reason
        matched_ref_indices.update(matched)

    for idx, ref in enumerate(reference_comments):
        if isinstance(ref, dict):
            ref["file_semantic_match"] = idx in matched_ref_indices

    gen_records = [
        entry["record"] for entries in gen_by_path.values() for entry in entries
    ]

    # 贪心去重：按生成顺序，评论命中的 GT 若已全部被此前评论覆盖则为重复命中，
    # 不计入命中数（precision 分子），避免重复命中虚高
    covered_gt_indices: set = set()
    matched_generated_count = 0
    for record in gen_records:
        new_hits = set(record["matched_gt_indices"]) - covered_gt_indices
        record["hit_new_gt"] = bool(new_hits)
        if new_hits:
            matched_generated_count += 1
            covered_gt_indices.update(record["matched_gt_indices"])

    return len(matched_ref_indices), matched_generated_count, gen_records
