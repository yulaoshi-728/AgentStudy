from __future__ import annotations

from agent_learning.config import PROJECT_ROOT
from agent_learning.rag import load_text, split_text


def main() -> None:
    path = PROJECT_ROOT / "data" / "library_rules.md"
    text = load_text(path)
    chunks = split_text(text, chunk_size=180, overlap=30)

    print(f"文档：{path}")
    print(f"总字符数：{len(text)}")
    print(f"切成 {len(chunks)} 块（chunk_size=180, overlap=30）")
    for index, chunk in enumerate(chunks, 1):
        print(f"\n--- 第 {index} 块（{len(chunk)} 字）---")
        print(chunk)


if __name__ == "__main__":
    main()
