from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import jieba

jieba.setLogLevel(logging.WARNING)

_HEADING = re.compile(r"^#{1,6}\s+\S")
_WORD_CHAR = re.compile(r"[0-9a-zA-Z\u4e00-\u9fff]")

STOPWORDS = {
    "的", "了", "是", "我", "你", "他", "她", "它", "我们", "你们", "他们",
    "这", "那", "这个", "那个", "这里", "那里", "吗", "呢", "啊", "吧",
    "请问", "请", "一下", "帮", "帮我", "问", "有", "没有", "还", "和",
    "与", "及", "或", "在", "到", "从", "把", "被", "让", "给", "对",
    "关于", "能", "能够", "可以", "会", "要", "想", "几", "多少", "什么",
    "怎么", "怎样", "如何", "为什么", "哪", "哪个", "哪里", "时候", "如果",
    "就", "都", "也", "很", "一个", "一种", "需要", "应该",
}


def load_text(path: str | Path) -> str:
    """读取 UTF-8 文本文档。"""
    return Path(path).read_text(encoding="utf-8")


def _split_sections(text: str) -> list[str]:
    """把 Markdown 按标题分节：标题和它下面的正文放在同一节里。"""
    sections: list[str] = []
    current: list[str] = []

    for line in text.splitlines():
        if _HEADING.match(line):
            if current:
                section = "\n".join(current).strip()
                if section:
                    sections.append(section)
            current = [line]
        else:
            current.append(line)

    if current:
        section = "\n".join(current).strip()
        if section:
            sections.append(section)

    return sections


def split_text(text: str, chunk_size: int = 180, overlap: int = 30) -> list[str]:
    """按标题分节，把过长的节切片，再把短节合并成不超过 chunk_size 的块。

    chunk_size：每块最多多少字符。
    overlap：切长节时，相邻两块重叠多少字符。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0:
        raise ValueError("overlap 不能小于 0")
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")

    text = text.strip()
    if not text:
        return []

    pieces: list[str] = []
    for section in _split_sections(text):
        if len(section) <= chunk_size:
            pieces.append(section)
            continue

        start = 0
        while start < len(section):
            end = min(start + chunk_size, len(section))
            pieces.append(section[start:end])
            if end >= len(section):
                break
            start = end - overlap

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 2 + len(piece) <= chunk_size:
            current = f"{current}\n\n{piece}"
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)

    return chunks


def extract_keywords(question: str) -> list[str]:
    """把问题切成关键词，并去掉常见虚词。"""
    keywords: list[str] = []
    for token in jieba.lcut_for_search(question):
        token = token.strip().lower()
        if not token or token in STOPWORDS:
            continue
        if not _WORD_CHAR.search(token):
            continue
        if token not in keywords:
            keywords.append(token)
    return keywords


def vector_search(
    question: str,
    chunks: list[str],
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """用本地 embedding 模型计算相似度，返回得分最高的 top_k 个块。"""
    if not chunks:
        return []

    from .embeddings import cosine_similarity, embed_query, embed_texts

    chunk_vectors = embed_texts(chunks)
    query_vector = embed_query(question)
    scores = cosine_similarity(query_vector, chunk_vectors)
    order = sorted(
        range(len(chunks)),
        key=lambda index: (-float(scores[index]), index),
    )[:top_k]

    return [
        {
            "chunk_index": index,
            "score": float(scores[index]),
            "text": chunks[index],
        }
        for index in order
    ]


def keyword_search(
    question: str,
    chunks: list[str],
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """用关键词出现次数给块打分，返回得分最高的 top_k 个块。"""
    keywords = extract_keywords(question)
    if not keywords:
        return []

    scored: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        lowered = chunk.lower()
        matched: list[str] = []
        score = 0
        for keyword in keywords:
            count = lowered.count(keyword)
            if count:
                matched.append(keyword)
                score += count * (1 + len(keyword))
        if score:
            scored.append(
                {
                    "chunk_index": index,
                    "score": score,
                    "matched_keywords": matched,
                    "text": chunk,
                }
            )

    scored.sort(key=lambda item: (-item["score"], item["chunk_index"]))
    return scored[:top_k]
