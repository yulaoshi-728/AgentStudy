from __future__ import annotations

import re
import time
from dataclasses import dataclass

from agent_learning.config import PROJECT_ROOT
from agent_learning.llm import complete
from agent_learning.rag import load_text, split_text, vector_search

SYSTEM_PROMPT = """你是一个简洁、诚实的助手。
只根据用户提供的资料回答问题；资料中没有的信息，回答“资料中没有找到相关说明”，不要编造。
回答末尾用“来源：<章节名>”标注来源。"""


@dataclass(frozen=True)
class Case:
    question: str
    expected: list[str] | None  # None 表示资料里没有答案，应该拒答


CASES = [
    Case("最多能借几本书？", ["5本", "2本"]),
    Case("普通图书借期多久？可以续借几次，续期多久？", ["30天", "1次", "15天"]),
    Case("逾期一天每本多少钱？单本最高多少？", ["0.5元", "20元"]),
    Case("预约最多几本，到书后保留几天？", ["3本", "3天"]),
    Case("图书馆的开放时间是什么？", ["9:00", "21:00"]),
    Case("新书借期多久？", ["14天"]),
    Case("图书馆有 Wi-Fi 吗？", None),
]

REFUSAL_MARKERS = (
    "没有找到",
    "未提及",
    "没有提到",
    "资料中没有",
    "无法确定",
    "不知道",
    "没有相关",
    "无法回答",
)


def grade(answer: str, expected: list[str] | None) -> bool:
    normalized = re.sub(r"\s+", "", answer)
    if expected is None:
        return any(marker in normalized for marker in REFUSAL_MARKERS)
    return all(term in normalized for term in expected)


def ask(question: str, context: str) -> tuple[str, int, float]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
    ]
    started = time.perf_counter()
    response = complete(messages, temperature=0, timeout=60)
    elapsed = time.perf_counter() - started
    usage = getattr(response, "usage", None)
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
    answer = (response.choices[0].message.content or "").strip()
    return answer, total_tokens, elapsed


def summarize(
    name: str,
    results: list[dict],
) -> dict[str, float | int]:
    passed = sum(1 for item in results if item["passed"])
    total_tokens = sum(item["tokens"] for item in results)
    llm_seconds = sum(item["llm_seconds"] for item in results)
    retrieval_seconds = sum(item["retrieval_seconds"] for item in results)
    print(
        f"{name:<12} 通过={passed}/{len(results)} | "
        f"总 tokens={total_tokens} | "
        f"LLM 时间={llm_seconds:.2f}s | "
        f"检索时间={retrieval_seconds:.2f}s"
    )
    return {
        "passed": passed,
        "total_tokens": total_tokens,
        "llm_seconds": llm_seconds,
        "retrieval_seconds": retrieval_seconds,
    }


def main() -> None:
    text = load_text(PROJECT_ROOT / "data" / "library_rules.md")
    chunks = split_text(text)

    # 先把 embedding 模型加载起来，避免把模型加载时间算到某一道题上。
    vector_search("预热", chunks, top_k=1)

    results = {"direct": [], "rag_top1": []}

    for case in CASES:
        print(f"\n问题：{case.question}")

        # 方案 A：把整篇文档直接交给模型。
        answer, tokens, seconds = ask(case.question, text)
        passed = grade(answer, case.expected)
        results["direct"].append(
            {
                "passed": passed,
                "tokens": tokens,
                "llm_seconds": seconds,
                "retrieval_seconds": 0.0,
                "answer": answer,
            }
        )
        print(f"  [直接全文] {'PASS' if passed else 'FAIL'} | tokens={tokens} | {seconds:.2f}s")
        print(f"    回答：{answer}")

        # 方案 B：向量检索 top-1，只把这一块交给模型。
        started = time.perf_counter()
        matches = vector_search(case.question, chunks, top_k=1)
        retrieval_seconds = time.perf_counter() - started
        context = matches[0]["text"] if matches else ""
        answer, tokens, seconds = ask(case.question, context)
        passed = grade(answer, case.expected)
        results["rag_top1"].append(
            {
                "passed": passed,
                "tokens": tokens,
                "llm_seconds": seconds,
                "retrieval_seconds": retrieval_seconds,
                "answer": answer,
            }
        )
        top1 = matches[0]["chunk_index"] + 1 if matches else "-"
        score = matches[0]["score"] if matches else 0.0
        print(f"  [RAG top1] {'PASS' if passed else 'FAIL'} | tokens={tokens} | {seconds:.2f}s")
        print(f"    第 {top1} 块 | 相似度={score:.4f}")
        print(f"    回答：{answer}")

    print("\n=== 汇总 ===")
    summarize("直接全文", results["direct"])
    summarize("RAG top1", results["rag_top1"])


if __name__ == "__main__":
    main()
