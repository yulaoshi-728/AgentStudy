from __future__ import annotations

import argparse

from agent_learning.config import PROJECT_ROOT
from agent_learning.rag import (
    extract_keywords,
    keyword_search,
    load_text,
    split_text,
)

DEFAULT_QUESTION = "最多能借几本书？"


def main() -> None:
    parser = argparse.ArgumentParser(description="关键词检索演示")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    args = parser.parse_args()

    text = load_text(PROJECT_ROOT / "data" / "library_rules.md")
    chunks = split_text(text, chunk_size=180, overlap=30)
    keywords = extract_keywords(args.question)
    results = keyword_search(args.question, chunks, top_k=2)

    print(f"问题：{args.question}")
    print(f"关键词：{keywords}")
    if not results:
        print("没有找到匹配的块。")
        return

    for rank, result in enumerate(results, 1):
        print(f"\n--- 第 {rank} 名：第 {result['chunk_index'] + 1} 块（得分 {result['score']}）---")
        print(f"命中关键词：{result['matched_keywords']}")
        print(result["text"])


if __name__ == "__main__":
    main()
