"""
AI内容检测模块
通过分析文本特征（句式重复度、词汇多样性、段落结构等）评估内容的AI生成概率
"""
import json
import re
import math
from collections import Counter
from llm import chat_stream


def analyze_text_features(text: str) -> dict:
    """
    纯统计层面的文本特征分析（不调用LLM）。

    Returns:
        {
            "total_chars": int,
            "total_sentences": int,
            "avg_sentence_length": float,
            "sentence_length_std": float,
            "vocabulary_richness": float,  # TTR (type-token ratio)
            "paragraph_uniformity": float, # 段落长度一致性 (0-1, 越高越均匀)
            "transition_word_ratio": float,
            "repetitive_patterns": float,
            "feature_score": float         # 0-100, 越高越像AI
        }
    """
    if not text or len(text.strip()) < 50:
        return {"error": "文本过短，无法分析", "feature_score": 0}

    # 基本统计
    chars = len(text)
    sentences = re.split(r'[。！？.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 2]
    total_sentences = max(len(sentences), 1)

    # 句子长度
    sent_lengths = [len(s) for s in sentences]
    avg_sent_len = sum(sent_lengths) / total_sentences

    # 句子长度标准差（AI文本通常标准差小，句子长度均匀）
    if total_sentences > 1:
        variance = sum((l - avg_sent_len) ** 2 for l in sent_lengths) / total_sentences
        sent_std = math.sqrt(variance)
    else:
        sent_std = 0

    # 词汇多样性 (TTR = unique words / total words)
    # AI文本通常词汇重复度高，TTR较低
    words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', text)
    total_words = max(len(words), 1)
    unique_words = len(set(words))
    ttr = unique_words / total_words

    # 段落长度一致性
    paragraphs = [p.strip() for p in text.split('\n') if len(p.strip()) > 10]
    if len(paragraphs) > 1:
        para_lengths = [len(p) for p in paragraphs]
        para_avg = sum(para_lengths) / len(para_lengths)
        para_var = sum((l - para_avg) ** 2 for l in para_lengths) / len(para_lengths)
        para_std = math.sqrt(para_var)
        # 归一化：标准差越小，一致性越高
        para_uniformity = max(0, 1 - para_std / max(para_avg, 1))
    else:
        para_uniformity = 0.5

    # 过渡词使用频率（AI文本喜欢用"此外"、"总之"、"值得注意的是"等）
    transition_words = [
        '此外', '另外', '此外', '总之', '综上', '因此', '所以', '然而', '但是',
        '值得注意的是', '总的来说', '换句话说', '与此同时', '不仅如此',
        '首先', '其次', '再次', '最后', '第一', '第二', '第三',
        'moreover', 'furthermore', 'however', 'therefore', 'in conclusion',
        'additionally', 'nevertheless', 'consequently', 'in summary',
    ]
    text_lower = text.lower()
    transition_count = sum(text_lower.count(w) for w in transition_words)
    transition_ratio = min(transition_count / max(total_sentences, 1), 1.0)

    # 重复模式检测（连续句子开头相同的比例）
    sent_starts = [s[:6] for s in sentences if len(s) > 6]
    start_counter = Counter(sent_starts)
    repeated_starts = sum(1 for c in start_counter.values() if c > 2)
    repetitive_ratio = repeated_starts / max(len(start_counter), 1)

    # ============================================================
    # 综合评分（各维度加权）
    # ============================================================
    score = 0

    # 1. 句子长度均匀度（AI: std小, 人类: std大）
    # std < 10 → 高AI倾向
    if sent_std < 8:
        score += 20
    elif sent_std < 15:
        score += 10
    elif sent_std > 30:
        score -= 5

    # 2. 词汇多样性（AI: TTR低）
    if ttr < 0.35:
        score += 20
    elif ttr < 0.45:
        score += 10
    elif ttr > 0.6:
        score -= 10

    # 3. 段落均匀度（AI: 段落长度接近）
    if para_uniformity > 0.8:
        score += 15
    elif para_uniformity > 0.6:
        score += 8

    # 4. 过渡词频率（AI: 过渡词多）
    if transition_ratio > 0.3:
        score += 15
    elif transition_ratio > 0.15:
        score += 8

    # 5. 重复模式（AI: 句式重复）
    if repetitive_ratio > 0.3:
        score += 15
    elif repetitive_ratio > 0.15:
        score += 8

    # 6. 文本长度加分（长文本更容易判断）
    if chars > 2000:
        score += 5

    # 限制在 0-100
    feature_score = max(0, min(100, score))

    return {
        "total_chars": chars,
        "total_sentences": total_sentences,
        "avg_sentence_length": round(avg_sent_len, 1),
        "sentence_length_std": round(sent_std, 1),
        "vocabulary_richness": round(ttr, 3),
        "paragraph_uniformity": round(para_uniformity, 3),
        "transition_word_ratio": round(transition_ratio, 3),
        "repetitive_patterns": round(repetitive_ratio, 3),
        "feature_score": feature_score,
    }


def detect_ai_content_stream(text: str, title: str = ""):
    """
    流式生成AI内容检测报告。

    结合统计特征分析 + LLM深度分析，给出综合AI概率评分。

    Args:
        text: 待检测的文本
        title: 文本标题（可选）

    Yields:
        文本片段（Markdown格式）
    """
    # 先做统计特征分析
    features = analyze_text_features(text)

    if "error" in features:
        yield features["error"]
        return

    # 截取文本用于LLM分析（避免过长）
    analysis_text = text[:6000] if len(text) > 6000 else text

    title_info = f"标题：{title}\n" if title else ""

    stats_info = f"""
统计特征分析结果：
- 总字数：{features['total_chars']}
- 句子数：{features['total_sentences']}
- 平均句长：{features['avg_sentence_length']}字
- 句长标准差：{features['sentence_length_std']}（越小表示句子长度越均匀）
- 词汇多样性(TTR)：{features['vocabulary_richness']}（越低表示词汇重复越多）
- 段落均匀度：{features['paragraph_uniformity']}（越高表示段落长度越接近）
- 过渡词频率：{features['transition_word_ratio']}（越高表示过渡词使用越频繁）
- 句式重复度：{features['repetitive_patterns']}（越高表示句式越重复）
- 统计特征AI评分：{features['feature_score']}/100
"""

    prompt = f"""你是一个AI内容检测专家。请分析以下文本，判断其是否由AI（如ChatGPT、文心一言等）生成。

{title_info}
文本内容：
{analysis_text}

{stats_info}

请结合以上统计特征和你自己的语言分析能力，从以下维度评估这段文本：

1. **语言风格**：是否有AI典型的"过度正式"、"过度平衡"的倾向
2. **句式结构**：是否句式单一重复，缺乏人类写作的节奏变化
3. **用词特征**：是否有AI常用的套话、废话、过渡词过多
4. **内容深度**：是否泛泛而谈缺乏具体细节和个人观点
5. **逻辑连贯性**：是否过于完美的逻辑结构（人类写作通常更随意）

请用Markdown格式输出检测报告：

### AI内容检测报告

#### 综合评分
**AI概率：XX%**（0%表示纯人类写作，100%表示高度疑似AI生成）

#### 各维度分析
（逐一分析上述5个维度，每个维度1-2句话）

#### 具体证据
（从原文中摘取2-3个典型的"AI特征"或"人类特征"作为证据）

#### 结论
（简要总结判断依据）

注意：
- 评分要客观，不要因为某些学术文本本身就很规范就判定为AI
- 人类写作也可能有一定的规律性，要综合判断
- 用中文输出
"""

    messages = [{"role": "user", "content": prompt}]
    yield from chat_stream(messages, temperature=0.2)
