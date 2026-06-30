"""
章节总结与全书概览生成模块
"""
import json
import re
from llm import chat, chat_stream


# ============================================================
# 章节总结
# ============================================================

def summarize_chapter(chapter: dict) -> dict:
    """
    对单个章节生成结构化总结。

    Args:
        chapter: {"id", "title", "start_page", "end_page", "content"}

    Returns:
        {
            "title": str,
            "one_line": str,           # 一句话概括
            "key_points": list[str],   # 核心要点
            "summary": str,            # 详细总结
            "page_range": str
        }
    """
    content = chapter.get("content", "")
    title = chapter.get("title", "未知章节")
    page_range = f"第{chapter.get('start_page', '?')}-{chapter.get('end_page', '?')}页"

    # 如果内容过长，截取前8000字符
    if len(content) > 8000:
        content = content[:8000] + "\n...(内容已截断)"

    prompt = f"""请仔细阅读以下章节内容，生成结构化总结。

章节标题：{title}
页码范围：{page_range}

章节内容：
{content}

请严格按照以下JSON格式输出总结（不要输出任何其他内容）：
{{
    "one_line": "用一句话概括本章核心内容（30字以内）",
    "key_points": ["要点1", "要点2", "要点3", "要点4"],
    "summary": "详细的章节总结，2-3段，200-400字，提炼核心论点和关键信息"
}}

要求：
1. 只基于原文内容总结，不要编造或添加原文没有的信息
2. 核心要点提取3-5个最重要的论点或结论
3. 详细总结要连贯流畅，不是要点的简单堆砌
4. 忽略冗余细节和重复内容，聚焦核心信息
5. 用中文输出
"""

    messages = [{"role": "user", "content": prompt}]
    response = chat(messages, temperature=0.3)

    # 解析JSON
    result = _extract_json_object(response)

    return {
        "title": title,
        "one_line": result.get("one_line", ""),
        "key_points": result.get("key_points", []),
        "summary": result.get("summary", ""),
        "page_range": page_range,
    }


def summarize_chapter_stream(chapter: dict):
    """流式生成章节总结（直接输出markdown文本）"""
    content = chapter.get("content", "")
    title = chapter.get("title", "未知章节")
    page_range = f"第{chapter.get('start_page', '?')}-{chapter.get('end_page', '?')}页"

    if len(content) > 8000:
        content = content[:8000] + "\n...(内容已截断)"

    prompt = f"""请仔细阅读以下章节内容，生成结构化的章节总结。

章节标题：{title}
页码范围：{page_range}

章节内容：
{content}

请用Markdown格式输出总结，包含以下部分：

### 一句话概括
（用一句话概括本章核心内容）

### 核心要点
- 要点1
- 要点2
- 要点3

### 详细总结
（2-3段的详细总结，200-400字，提炼核心论点和关键信息）

要求：
1. 只基于原文内容总结，不要编造
2. 核心要点提取3-5个最重要的论点
3. 用中文输出
"""

    messages = [{"role": "user", "content": prompt}]
    yield from chat_stream(messages, temperature=0.3)


# ============================================================
# 全书概览
# ============================================================

def generate_overview_stream(chapter_summaries: list[dict]):
    """
    流式生成全书概览。

    Args:
        chapter_summaries: [{"title", "one_line", "key_points", "summary", "page_range"}]

    Yields:
        全书概览文本片段（Markdown格式）
    """
    # 拼接所有章节总结作为上下文
    summary_text = ""
    for i, cs in enumerate(chapter_summaries):
        summary_text += f"\n\n## 第{i+1}章：{cs['title']}\n"
        summary_text += f"页码：{cs['page_range']}\n"
        summary_text += f"概括：{cs.get('one_line', '')}\n"
        key_points = cs.get("key_points", [])
        if key_points:
            summary_text += "要点：" + "；".join(key_points) + "\n"
        summary_text += f"总结：{cs.get('summary', '')}\n"

    # 如果总结合果过长，截取
    if len(summary_text) > 10000:
        summary_text = summary_text[:10000] + "\n...(内容已截断)"

    prompt = f"""以下是一本书各章节的总结。请基于这些总结，生成一份全书概览。

各章节总结：
{summary_text}

请用Markdown格式输出全书概览，包含以下部分：

## 全书主旨
（2-3句话概括全书的核心主题和主旨）

## 章节脉络
（梳理各章节之间的逻辑关系，说明全书是如何展开论述的。按章节顺序，简要说明每章在全书中的作用）

## 关键结论
- 结论1
- 结论2
- 结论3
（提炼全书最重要的3-5个结论或观点）

## 阅读建议
（给读者的阅读建议，包括哪些章节值得重点阅读、阅读顺序建议等）

要求：
1. 只基于提供的章节总结生成概览，不要编造内容
2. 各章节之间的逻辑关系要清晰
3. 用中文输出，语言流畅
"""

    messages = [{"role": "user", "content": prompt}]
    yield from chat_stream(messages, temperature=0.4)


# ============================================================
# 工具函数
# ============================================================

def _extract_json_object(text: str) -> dict:
    """从LLM回复中提取JSON对象"""
    text = text.strip()

    # 移除markdown代码块标记
    text = re.sub(r'^```json\s*', '', text)
    text = re.sub(r'^```\s*', '', text)
    text = re.sub(r'\s*```$', '', text)

    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 尝试提取第一个JSON对象
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    return {}
