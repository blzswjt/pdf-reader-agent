"""
向量嵌入与相似度检索模块
将文档分块并向量化，支持基于余弦相似度的语义检索
"""
import numpy as np
from llm import get_embeddings


class VectorIndex:
    """文档向量索引，支持构建和检索"""

    def __init__(self):
        self.chunks = []          # 文本块列表
        self.vectors = None       # numpy 向量矩阵
        self._built = False

    def build(self, chapters: list[dict], chunk_size: int = 800, overlap: int = 100) -> int:
        """
        构建向量索引。

        Args:
            chapters: 章节列表 [{"id", "title", "start_page", "end_page", "content"}]
            chunk_size: 每块最大字符数
            overlap: 块之间的重叠字符数

        Returns:
            构建的文本块总数
        """
        self.chunks = []

        # 将每章内容分块
        for ch in chapters:
            content = ch.get("content", "")
            if not content:
                continue

            chapter_id = ch["id"]
            chapter_title = ch["title"]
            start_page = ch.get("start_page", 0)
            end_page = ch.get("end_page", 0)

            # 按字符分块
            chunks = self._split_text(content, chunk_size, overlap)

            for j, chunk in enumerate(chunks):
                self.chunks.append({
                    "chunk_id": len(self.chunks),
                    "chapter_id": chapter_id,
                    "chapter_title": chapter_title,
                    "page_range": f"第{start_page}-{end_page}页",
                    "text": chunk,
                })

        if not self.chunks:
            self._built = False
            return 0

        # 批量生成向量嵌入
        texts = [c["text"] for c in self.chunks]
        embeddings = get_embeddings(texts)

        self.vectors = np.array(embeddings, dtype=np.float32)
        # 归一化向量（便于计算余弦相似度）
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.vectors = self.vectors / norms

        self._built = True
        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        检索与查询最相关的文本块。

        Args:
            query: 用户查询文本
            top_k: 返回的文本块数量

        Returns:
            [{"chapter_id", "chapter_title", "page_range", "text", "score"}]
        """
        if not self._built or not self.chunks:
            return []

        # 生成查询向量
        query_embedding = get_embeddings([query])[0]
        query_vec = np.array(query_embedding, dtype=np.float32)
        # 归一化
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

        # 计算余弦相似度（向量已归一化，直接点积）
        scores = self.vectors @ query_vec

        # 取 top_k
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                "chapter_id": chunk["chapter_id"],
                "chapter_title": chunk["chapter_title"],
                "page_range": chunk["page_range"],
                "text": chunk["text"],
                "score": float(scores[idx]),
            })

        return results

    @property
    def is_built(self) -> bool:
        return self._built

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @staticmethod
    def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        """将文本按指定大小分块，带重叠"""
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap

        return chunks
