"""
关键概念词典模块
从章节内容中提取关键术语和定义
"""
import json
import re
from llm import chat_stream


def extract_glossary_stream(chapter: dict):
    """
    流式提取章节中的关键概念和术语。

    Args:
        chapter: {"id", "title", "start_page", "end_page", "content"}

    Yields:
        文本片段（JSON格式的术语列表）
    """
    content = chapter.get("content", "")
    title = chapter.get("title", "未知章节")

    if len(content) > 8000:
        content = content[:8000] + "\n...(已截断)"

    prompt = f"""请从以下章节内容中提取关键概念和专业术语。

章节标题：{title}

章节内容：
{content}

请提取该章节中最重要的专业术语、概念、方法或框架，并为每个术语提供简明定义。

请严格按以下JSON数组格式输出（不要输出其他内容）：
[
    {{"term": "术语名称", "definition": "简明定义（一句话，30字以内）", "importance": "high/medium/low"}},
    {{"term": "术语名称", "definition": "简明定义", "importance": "high/medium/low"}}
]

要求：
1. 提取5-10个最重要的术语
2. 定义要简洁准确，基于原文内容
3. importance 标注术语的重要程度：high（核心概念）、medium（重要概念）、low（辅助概念）
4. 按重要性从高到低排序
5. 用中文输出
"""

    messages = [{"role": "user", "content": prompt}]
    yield from chat_stream(messages, temperature=0.2)


def merge_glossaries(glossaries: dict, chapters: list) -> list:
    """
    合并所有章节的术语表，去重并按重要性排序。

    Args:
        glossaries: {chapter_id: [terms]}
        chapters: [{"id", "title", ...}]

    Returns:
        合并去重后的术语列表
    """
    all_terms = {}
    chapter_map = {ch["id"]: ch["title"] for ch in chapters}

    for chapter_id, terms in glossaries.items():
        chapter_title = chapter_map.get(chapter_id, f"章节{chapter_id}")
        for term in terms:
            t = term.get("term", "").strip()
            if not t:
                continue

            if t in all_terms:
                # 已存在，追加来源章节
                existing = all_terms[t]
                if chapter_title not in existing["chapters"]:
                    existing["chapters"].append(chapter_title)
                # 保留更高的重要性
                importance_order = {"high": 3, "medium": 2, "low": 1}
                if importance_order.get(term.get("importance", "low"), 1) > importance_order.get(existing["importance"], "low"):
                    existing["importance"] = term["importance"]
                    existing["definition"] = term["definition"]
            else:
                all_terms[t] = {
                    "term": t,
                    "definition": term.get("definition", ""),
                    "importance": term.get("importance", "medium"),
                    "chapters": [chapter_title],
                    "chapter_ids": [chapter_id],
                }

    # 排序：high > medium > low，同级别按字母序
    importance_order = {"high": 0, "medium": 1, "low": 2}
    sorted_terms = sorted(
        all_terms.values(),
        key=lambda x: (importance_order.get(x["importance"], 2), x["term"])
    )

    return sorted_terms
