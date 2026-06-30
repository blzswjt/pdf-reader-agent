"""
PDF 文档处理器 - 解析 PDF 并自动检测章节
支持四级章节检测策略：书签目录 > 字体大小分析 > 正则模式匹配 > AI智能分析 > 固定页数分块(兜底)
"""
import fitz  # PyMuPDF
from pathlib import Path
import re
import json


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

    # 四级章节检测策略
    chapters = _detect_chapters_by_toc(doc, page_texts)
    if not chapters:
        chapters = _detect_chapters_by_font(doc, page_texts)
    if not chapters:
        chapters = _detect_chapters_by_regex(page_texts)
    if not chapters:
        # 尝试 AI 辅助检测
        chapters = _detect_chapters_by_ai(page_texts)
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
    toc = doc.get_toc()
    if not toc:
        return []

    chapters = []
    for i, (level, title, page) in enumerate(toc):
        title = title.strip()
        if not title or level > 2:
            continue

        start_page = page - 1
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
    merged = _merge_small_chapters(chapters)
    return merged if len(merged) >= 2 else []


# ============================================================
# 策略2: 字体大小分析
# ============================================================
def _detect_chapters_by_font(doc, page_texts: list) -> list:
    """通过分析字体大小检测章节标题"""
    total_pages = len(doc)
    heading_candidates = []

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

    size_counter = {}
    for size in font_sizes:
        rounded = round(size, 1)
        size_counter[rounded] = size_counter.get(rounded, 0) + 1

    if not size_counter:
        return []

    body_size = max(size_counter, key=size_counter.get)
    heading_threshold = body_size * 1.2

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

    heading_candidates.sort(key=lambda x: x["page"])
    filtered = [heading_candidates[0]]
    for hc in heading_candidates[1:]:
        if hc["page"] > filtered[-1]["page"]:
            filtered.append(hc)

    if len(filtered) < 2:
        return []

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
# 策略2.5: 正则模式匹配
# ============================================================
def _detect_chapters_by_regex(page_texts: list) -> list:
    """通过正则表达式匹配常见章节标题模式"""
    patterns = [
        # 第X章/节/部分 标题
        r'^(第[一二三四五六七八九十百千\d]+[章节课篇部])\s*(.*)',
        # Chapter X
        r'^(Chapter\s+\d+[\.:]?\s*)(.*)',
        # Part X
        r'^(Part\s+[IVX\d]+[\.:]?\s*)(.*)',
        # 数字. 标题 格式（如 "1. 引言"）
        r'^(\d{1,2}[\.\、]\s*)(.{2,40})$',
    ]

    heading_candidates = []

    for page_num, text in enumerate(page_texts):
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if not line or len(line) > 60:
                continue

            for pattern in patterns:
                match = re.match(pattern, line, re.IGNORECASE)
                if match:
                    title = line
                    heading_candidates.append({
                        "title": title,
                        "page": page_num,
                    })
                    break

    if len(heading_candidates) < 2:
        return []

    # 去重（同一页只保留第一个）
    heading_candidates.sort(key=lambda x: x["page"])
    filtered = [heading_candidates[0]]
    for hc in heading_candidates[1:]:
        if hc["page"] > filtered[-1]["page"] + 1:
            filtered.append(hc)
        elif hc["page"] == filtered[-1]["page"]:
            pass  # 同页跳过

    if len(filtered) < 2:
        return []

    total_pages = len(page_texts)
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

    merged = _merge_small_chapters(chapters)
    return merged if len(merged) >= 2 else []


# ============================================================
# 策略3: AI 智能分析
# ============================================================
def _detect_chapters_by_ai(page_texts: list) -> list:
    """使用 LLM 分析 PDF 前几页来识别章节结构"""
    try:
        from llm import chat

        total_pages = len(page_texts)
        if total_pages < 5:
            return []

        # 取前 15 页文本（通常包含目录）
        sample_pages = []
        for i in range(min(15, total_pages)):
            text = page_texts[i].strip()
            if text:
                sample_pages.append(f"--- 第{i+1}页 ---\n{text[:2000]}")

        sample_text = "\n\n".join(sample_pages)

        # 同时取一些中间页面来辅助判断
        mid_pages = []
        for i in range(15, total_pages, max(1, total_pages // 10)):
            text = page_texts[i].strip()
            if text:
                mid_pages.append(f"--- 第{i+1}页 ---\n{text[:500]}")

        if mid_pages:
            sample_text += "\n\n以下是部分中间页面的摘要：\n" + "\n".join(mid_pages[:5])

        prompt = f"""你是一个PDF文档结构分析专家。请分析以下PDF的页面内容，识别其章节结构。

总页数：{total_pages}页

以下是PDF前几页和部分页面的内容：

{sample_text}

请根据以上信息，分析这本书的章节结构。注意：
1. 有些书有明确的目录页，请从中提取章节信息
2. 有些书没有目录，请根据页面内容中的标题标记来推断章节
3. 如果确实无法判断章节结构，请返回空数组

请严格按以下JSON格式输出（不要输出任何其他内容）：
[
    {{"title": "章节标题", "start_page": 起始页码(从1开始)}},
    {{"title": "章节标题", "start_page": 起始页码(从1开始)}}
]

要求：
1. start_page 必须是实际存在的页码（1到{total_pages}之间）
2. 按页码从小到大排序
3. 至少包含2个章节，最多不超过50个
4. 如果无法确定，返回空数组 []
"""

        messages = [{"role": "user", "content": prompt}]
        response = chat(messages, temperature=0.1)

        # 解析结果
        text = response.strip()
        text = re.sub(r'^```json\s*', '', text)
        text = re.sub(r'^```\s*', '', text)
        text = re.sub(r'\s*```$', '', text)

        start = text.find('[')
        end = text.rfind(']')
        if start == -1 or end == -1:
            return []

        ai_chapters = json.loads(text[start:end + 1])

        if not ai_chapters or len(ai_chapters) < 2:
            return []

        # 验证并构建章节
        valid_chapters = []
        for ch in ai_chapters:
            title = ch.get("title", "").strip()
            page = ch.get("start_page", 0)
            if title and isinstance(page, int) and 1 <= page <= total_pages:
                valid_chapters.append({"title": title, "start_page": page})

        if len(valid_chapters) < 2:
            return []

        # 排序
        valid_chapters.sort(key=lambda x: x["start_page"])

        # 构建完整章节数据
        chapters = []
        for i, ch in enumerate(valid_chapters):
            start_page = ch["start_page"] - 1  # 转为 0-based
            if i + 1 < len(valid_chapters):
                end_page = valid_chapters[i + 1]["start_page"] - 2
            else:
                end_page = total_pages - 1

            if end_page < start_page:
                end_page = start_page

            content = "\n".join(page_texts[start_page:end_page + 1])

            chapters.append({
                "title": ch["title"],
                "start_page": start_page + 1,
                "end_page": end_page + 1,
                "content": content.strip(),
            })

        return chapters if len(chapters) >= 2 else []

    except Exception:
        return []


# ============================================================
# 策略4: 固定页数分块（兜底方案）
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
            "title": f"第{chapter_num}部分 (第{start + 1}-{end + 1}页)",
            "start_page": start + 1,
            "end_page": end + 1,
            "content": content.strip(),
        })
        chapter_num += 1

    return chapters


# ============================================================
# 工具函数
# ============================================================
def _merge_small_chapters(chapters: list, min_chars: int = 100) -> list:
    """合并过小的章节"""
    merged = []
    for ch in chapters:
        if merged and len(ch["content"]) < min_chars:
            merged[-1]["end_page"] = ch["end_page"]
            merged[-1]["content"] += "\n" + ch["content"]
        else:
            merged.append(ch)
    return merged
