"""
智能阅读路径推荐模块
根据用户兴趣推荐最佳阅读顺序
"""
from llm import chat_stream


def suggest_reading_path_stream(topic: str, chapter_summaries: list, book_title: str):
    """
    流式生成智能阅读路径推荐。

    Args:
        topic: 用户关心的主题/目标
        chapter_summaries: [{"title", "one_line", "key_points", "summary", "page_range"}]
        book_title: 书名

    Yields:
        推荐文本片段（Markdown格式）
    """
    summary_text = ""
    for i, cs in enumerate(chapter_summaries):
        summary_text += f"\n## 第{i+1}章：{cs['title']}\n"
        summary_text += f"页码：{cs.get('page_range', '')}\n"
        if cs.get('one_line'):
            summary_text += f"概述：{cs['one_line']}\n"
        key_points = cs.get('key_points', [])
        if key_points:
            summary_text += "核心要点：" + "；".join(key_points) + "\n"
        if cs.get('summary'):
            summary_text += f"总结：{cs['summary'][:200]}\n"

    if len(summary_text) > 8000:
        summary_text = summary_text[:8000] + "\n...(已截断)"

    prompt = f"""你是一位资深的阅读顾问。用户正在阅读《{book_title}》，并且对"{topic}"这个主题特别感兴趣。

请根据以下各章节的内容概要，为用户推荐一条个性化的阅读路径。

各章节概要：
{summary_text}

请用 Markdown 格式输出阅读路径推荐，包含以下部分：

### 阅读目标分析
（简要分析用户的阅读目标，以及这本书能如何帮助ta）

### 推荐阅读路径
（按推荐顺序列出章节，每章标注阅读策略）

对于每一章，请使用以下格式：

**第X章：章节标题** `精读` / `略读` / `选读` / `跳过`
- 推荐理由：（为什么推荐这个阅读策略，这章对用户目标有什么帮助）
- 重点关注：（如果精读/略读，应该重点关注哪些内容）

阅读策略说明：
- `精读`：对用户目标最重要，需要仔细阅读
- `略读`：有一定相关性，快速浏览即可
- `选读`：可选，时间充裕时阅读
- `跳过`：与用户目标关系不大

### 阅读建议
（给出总体阅读建议，包括预计阅读时间、阅读顺序的逻辑等）

要求：
1. 根据用户的兴趣主题个性化推荐
2. 阅读策略要合理，不要所有章节都精读
3. 推荐理由要具体，说明与用户目标的关联
4. 用中文输出
"""

    messages = [{"role": "user", "content": prompt}]
    yield from chat_stream(messages, temperature=0.4)
