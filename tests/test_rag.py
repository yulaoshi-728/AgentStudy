import pytest

from agent_learning.config import PROJECT_ROOT
from agent_learning.rag import (
    extract_keywords,
    keyword_search,
    load_text,
    split_text,
)


def test_empty_text() -> None:
    assert split_text("") == []


def test_short_text_stays_one_chunk() -> None:
    text = "第一段\n\n第二段"
    assert split_text(text, chunk_size=100, overlap=10) == [text]


def test_long_text_splits_and_respects_size() -> None:
    text = "这是一个很长的段落。" * 100
    chunks = split_text(text, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(chunk) <= 50 for chunk in chunks)


def test_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, overlap=10)


def _library_chunks() -> list[str]:
    text = load_text(PROJECT_ROOT / "data" / "library_rules.md")
    return split_text(text)


def test_extract_keywords() -> None:
    keywords = extract_keywords("最多能借几本书？")
    assert "最多" in keywords
    assert "借" in keywords


def test_keyword_search_borrow_limit() -> None:
    results = keyword_search("最多能借几本书？", _library_chunks())
    assert results
    assert results[0]["chunk_index"] == 0


def test_keyword_search_overdue() -> None:
    results = keyword_search("逾期一天多少钱？", _library_chunks())
    assert results
    assert results[0]["chunk_index"] == 1


def test_keyword_search_without_keywords() -> None:
    assert keyword_search("的了吗？", _library_chunks()) == []
