"""
LLM 客户端封装 - OpenAI 兼容接口
支持对话生成与文本向量嵌入
"""
import os
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent / ".env")

_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
        )
    return _client


def get_model() -> str:
    return os.getenv("LLM_MODEL", "qwen-plus-latest")


def get_embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", "text-embedding-v3")


def chat(messages: list[dict], temperature: float = 0.3) -> str:
    """同步调用 LLM，返回完整文本"""
    client = get_client()
    response = client.chat.completions.create(
        model=get_model(),
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content


def chat_stream(messages: list[dict], temperature: float = 0.3):
    """流式调用 LLM，逐步 yield 文本片段"""
    client = get_client()
    stream = client.chat.completions.create(
        model=get_model(),
        messages=messages,
        temperature=temperature,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


def get_embeddings(texts: list[str], batch_size: int = 10) -> list[list[float]]:
    """
    批量生成文本向量嵌入。
    每批最多 batch_size 条文本（DashScope text-embedding-v3 限制为10）。
    """
    client = get_client()
    model = get_embedding_model()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(
            model=model,
            input=batch,
        )
        # 按 index 排序确保顺序正确
        batch_embeddings = [None] * len(batch)
        for item in response.data:
            batch_embeddings[item.index] = item.embedding
        all_embeddings.extend(batch_embeddings)

    return all_embeddings
