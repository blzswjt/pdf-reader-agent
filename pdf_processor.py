"""
PDF 文档处理器 - 解析 PDF 并自动检测章节
支持三级章节检测策略：书签目录 > 字体大小分析 > 固定页数分块
"""
import fitz  # PyMuPDF
from pathlib import Path
import re


def parse_pdf(file_path: str) -> dict:
    """
    解析 PDF 文件，返回结构化内容。

    Returns:
        {
            "total_pages": int,
            "metadata": {"title": str, "author": str},
            "chapters": [{"id", "title", "start_page", "end_page", "content"}],
            "full_text": str
        }
    """
    path = Path(file_path)
    if not path.exists():
        return {"total_pages": 0, "metadata": {}, "chapters": [], "full_text": ""}

    doc = fitz.open(str(path))
    total_pages = len(doc)

    # 提取元数据
    meta = doc.metadata or {}
    metadata = {
        "title": meta.get("title", "") or path.stem,
        "author": meta.get("author", ""),
    }

    # 提取每页文本
    page_texts = []
    for page_num in range(total_pages):
        page = doc[page_num]
        text = page.get_text("text")
        page_texts.append(text)

    full_text = "\n".join(page_texts)

    # 三级章节检测策略
    chapters = _detect_chapters_by_toc(doc, page_texts)
    if not chapters:
        chapters = _detect_chapters_by_font(doc, page_texts)
    if not chapters:
        chapters = _detect_chapters_by_pages(page_texts, pages_per_chapter=20)

    # 给每章分配 id
    for i, ch in enumerate(chapters):
        ch["id"] = i

    doc.close()

    return {
        "total_pages": total_pages,
        "metadata": metadata,
        "chapters": chapters,
        "full_text": full_text,
    }


# ============================================================
# 策略1: 使用 PDF 书签目录
# ============================================================
def _detect_chapters_by_toc(doc, page_texts: list) -> list:
    """通过 PDF 内置书签目录检测章节"""
    toc = doc.get_toc()  # [[level, title, page], ...]
    if not toc:
        return []

    chapters = []
    for i, (level, title, page) in enumerate(toc):
        title = title.strip()
        if not title or level > 2:
            continue

        start_page = page - 1  # PyMuPDF 页码从1开始，转为0-based
        if start_page < 0:
            start_page = 0

        end_page = len(page_texts) - 1
        for j in range(i + 1, len(toc)):
            next_level, _, next_page = toc[j]
            if next_level <= level:
                end_page = next_page - 2
                break

        if end_page < start_page:
            end_page = start_page

        content = "\n".join(page_texts[start_page:end_page + 1])

        chapters.append({
            "title": title,
            "start_page": start_page + 1,
            "end_page": end_page + 1,
            "content": content.strip(),
        })

    if len(chapters) < 2:
        return []

    # 合并过小的章节
    merged = []
    for ch in chapters:
        if merged and len(ch["content"]) < 100:
            merged[-1]["end_page"] = ch["end_page"]
            merged[-1]["content"] += "\n" + ch["content"]
        else:
            merged.append(ch)

    return merged if len(merged) >= 2 else []


# ============================================================
# 策略2: 字体大小分析
# ============================================================
def _detect_chapters_by_font(doc, page_texts: list) -> list:
    """通过分析字体大小检测章节标题"""
    total_pages = len(doc)
    heading_candidates = []

    # 收集所有文本块的字体大小
    font_sizes = []
    for page_num in range(total_pages):
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    text = span["text"].strip()
                    if text:
                        font_sizes.append(span["size"])

    if not font_sizes:
        return []

    # 计算字体大小分布
    size_counter = {}
    for size in font_sizes:
        rounded = round(size, 1)
        size_counter[rounded] = size_counter.get(rounded, 0) + 1

    if not size_counter:
        return []

    # 最常见的字体大小 = 正文
    body_size = max(size_counter, key=size_counter.get)
    heading_threshold = body_size * 1.2

    # 扫描所有页面，收集标题候选
    for page_num in range(total_pages):
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                line_text = ""
                max_size = 0
                for span in line["spans"]:
                    line_text += span["text"]
                    if span["size"] > max_size:
                        max_size = span["size"]

                line_text = line_text.strip()
                if not line_text:
                    continue

                if (max_size >= heading_threshold
                        and len(line_text) <= 50
                        and not re.match(r'^\d+$', line_text)
                        and len(line_text) >= 2):
                    heading_candidates.append({
                        "title": line_text,
                        "page": page_num,
                    })

    if len(heading_candidates) < 2:
        return []

    # 按页码排序并去重
    heading_candidates.sort(key=lambda x: x["page"])
    filtered = [heading_candidates[0]]
    for hc in heading_candidates[1:]:
        if hc["page"] > filtered[-1]["page"]:
            filtered.append(hc)

    if len(filtered) < 2:
        return []

    # 构建章节
    chapters = []
    for i, hc in enumerate(filtered):
        start_page = hc["page"]
        if i + 1 < len(filtered):
            end_page = filtered[i + 1]["page"] - 1
        else:
            end_page = total_pages - 1

        if end_page < start_page:
            end_page = start_page

        content = "\n".join(page_texts[start_page:end_page + 1])

        chapters.append({
            "title": hc["title"],
            "start_page": start_page + 1,
            "end_page": end_page + 1,
            "content": content.strip(),
        })

    return chapters


# ============================================================
# 策略3: 固定页数分块（兜底方案）
# ============================================================
def _detect_chapters_by_pages(page_texts: list, pages_per_chapter: int = 20) -> list:
    """按固定页数分块作为兜底方案"""
    total_pages = len(page_texts)
    if total_pages == 0:
        return []

    chapters = []
    chapter_num = 1

    for start in range(0, total_pages, pages_per_chapter):
        end = min(start + pages_per_chapter - 1, total_pages - 1)
        content = "\n".join(page_texts[start:end + 1])

        chapters.append({
            "title": f"第{chapter_num}章 (第{start + 1}-{end + 1}页)",
            "start_page": start + 1,
            "end_page": end + 1,
            "content": content.strip(),
        })
        chapter_num += 1

    return chapters
