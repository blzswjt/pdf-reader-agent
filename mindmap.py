"""
知识思维导图生成模块
使用 LLM 生成 Mermaid mindmap 语法
"""
from llm import chat_stream, chat


def generate_mindmap_stream(book_title: str, chapter_summaries: list):
    """
    流式生成全书知识思维导图（Mermaid mindmap 语法）。

    Args:
        book_title: 书名
        chapter_summaries: [{"title", "one_line", "key_points", "summary", "page_range"}]
    """
    summary_text = ""
    for i, cs in enumerate(chapter_summaries):
        summary_text += f"\n第{i+1}章：{cs['title']}\n"
        if cs.get('one_line'):
            summary_text += f"概述：{cs['one_line']}\n"
        key_points = cs.get('key_points', [])
        if key_points:
            summary_text += "要点：" + "；".join(key_points) + "\n"

    if len(summary_text) > 8000:
        summary_text = summary_text[:8000] + "\n...(已截断)"

    prompt = f"""请根据以下书籍的章节信息，生成一个知识思维导图。

书名：{book_title}

章节信息：
{summary_text}

请输出 Mermaid mindmap 格式的思维导图。注意：
1. 第一行必须是 "mindmap"
2. 根节点用 (( )) 包裹，表示书名
3. 第二层是各章节标题
4. 第三层是每章的核心要点（每章2-3个最重要的要点）
5. 节点文本要简短，每个不超过15个字
6. 不要使用特殊字符（如引号、冒号、括号等）
7. 使用缩进表示层级关系（用空格缩进）

示例格式：
mindmap
  root((书名))
    第一章标题
      要点一
      要点二
    第二章标题
      要点一
      要点二

请直接输出思维导图内容，不要其他说明文字。
"""

    messages = [{"role": "user", "content": prompt}]
    yield from chat_stream(messages, temperature=0.3)


def generate_chapter_mindmap_stream(chapter: dict, summary: dict = None):
    """
    流式生成单章知识思维导图。

    Args:
        chapter: {"id", "title", "start_page", "end_page", "content"}
        summary: 章节总结（可选）
    """
    title = chapter.get("title", "未知章节")
    content = chapter.get("content", "")

    if len(content) > 6000:
        content = content[:6000] + "\n...(已截断)"

    # 如果有总结，优先使用总结
    context = ""
    if summary:
        context = f"章节总结：\n一句话概括：{summary.get('one_line', '')}\n"
        if summary.get('key_points'):
            context += "核心要点：" + "；".join(summary['key_points']) + "\n"
        context += f"详细总结：{summary.get('summary', '')}\n\n"
        context += f"以下是原文（供参考）：\n{content}"
    else:
        context = content

    prompt = f"""请根据以下章节内容，生成一个知识思维导图。

章节标题：{title}

{context}

请输出 Mermaid mindmap 格式的思维导图。注意：
1. 第一行必须是 "mindmap"
2. 根节点用 (( )) 包裹，表示章节标题
3. 第二层是该章节的主要知识点/主题
4. 第三层是每个知识点的细节或子概念
5. 节点文本要简短，每个不超过15个字
6. 不要使用特殊字符（如引号、冒号、括号等）
7. 使用缩进表示层级关系

请直接输出思维导图内容，不要其他说明文字。
"""

    messages = [{"role": "user", "content": prompt}]
    yield from chat_stream(messages, temperature=0.3)
