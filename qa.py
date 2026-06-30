"""
基于向量检索的智能答疑模块
"""
from llm import chat_stream
from embeddings import VectorIndex


def answer_stream(question: str, vector_index: VectorIndex, chat_history: list = None):
    """
    基于文档内容的流式问答。

    Args:
        question: 用户问题
        vector_index: 已构建的向量索引
        chat_history: 对话历史 [{"role": "user"/"assistant", "content": str}]

    Yields:
        答案文本片段
    """
    # 检索相关文本块
    results = vector_index.search(question, top_k=5)

    if not results:
        yield "抱歉，当前文档尚未建立索引，无法回答问题。请先上传PDF文档。"
        return

    # 拼接检索到的上下文
    context_parts = []
    sources = []
    seen_chapters = set()

    for r in results:
        context_parts.append(
            f"【来自：{r['chapter_title']}（{r['page_range']}）】\n{r['text']}"
        )
        if r["chapter_id"] not in seen_chapters:
            sources.append(f"《{r['chapter_title']}》{r['page_range']}")
            seen_chapters.add(r["chapter_id"])

    context = "\n\n---\n\n".join(context_parts)

    # 限制上下文长度
    if len(context) > 12000:
        context = context[:12000] + "\n...(内容已截断)"

    source_text = "、".join(sources)

    # 构建系统提示
    system_prompt = f"""你是一个智能阅读助手。请根据以下从文档中检索到的相关片段回答用户的问题。

要求：
1. 只基于提供的文档片段内容回答，不要编造信息
2. 回答要准确、简洁、有条理，使用Markdown格式
3. 如果文档片段中没有足够的信息回答问题，请说明"根据现有文档内容，无法完整回答这个问题"
4. 回答时可以适当引用原文关键内容
5. 用中文回答

以下是从文档中检索到的相关片段：

{context}

---
以上片段来源于：{source_text}
"""

    # 构建消息列表
    messages = [{"role": "system", "content": system_prompt}]

    # 添加对话历史（最近4轮）
    if chat_history:
        for msg in chat_history[-8:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": question})

    # 流式输出答案
    yield from chat_stream(messages, temperature=0.3)
