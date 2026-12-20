from __future__ import annotations

import argparse

from agent_learning.config import PROJECT_ROOT
from agent_learning.rag import load_text, split_text, vector_search

DEFAULT_QUESTION = "罚金怎么算？"


def main() -> None:
    parser = argparse.ArgumentParser(description="向量检索演示")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    args = parser.parse_args()

    text = load_text(PROJECT_ROOT / "data" / "library_rules.md")
    chunks = split_text(text, chunk_size=180, overlap=30)
    results = vector_search(args.question, chunks, top_k=2)

    print(f"问题：{args.question}")
    print("模型：BAAI/bge-small-zh-v1.5（本地）")
    if not results:
        print("没有找到匹配的块。")
        return

    for rank, result in enumerate(results, 1):
        print(
            f"\n--- 第 {rank} 名：第 {result['chunk_index'] + 1} 块"
            f"（相似度 {result['score']:.4f}）---"
        )
        print(result["text"])


if __name__ == "__main__":
    main()
