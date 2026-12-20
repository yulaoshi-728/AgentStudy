from __future__ import annotations

from agent_learning.agent import AgentSession
from agent_learning.config import get_settings

HELP = """命令：
  /history  查看当前会话里保存的 messages
  /reset    清空对话记忆，重新开始
  /exit     退出
  其他内容直接作为问题输入。
"""


def _redact(text: str, secret: str | None) -> str:
    if secret:
        text = text.replace(secret, "***")
    return text


def main() -> int:
    session = AgentSession()
    print("多轮对话 Agent 已启动。")
    print(HELP)

    while True:
        try:
            user_input = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "/exit", "退出"}:
            print("已退出。")
            return 0
        if user_input.lower() in {"reset", "/reset"}:
            session.reset()
            print("记忆已清空，重新开始。\n")
            continue
        if user_input.lower() in {"history", "/history"}:
            print(f"当前 messages 共 {len(session.messages)} 条：")
            for index, message in enumerate(session.messages, 1):
                content = (message.get("content") or "").replace("\n", " ")
                print(f"  {index}. {message.get('role')}: {content[:100]}")
            print()
            continue
        if user_input.lower() in {"help", "/help"}:
            print(HELP)
            continue

        try:
            answer = session.ask(user_input)
        except Exception as exc:
            message = str(exc)
            try:
                secret = get_settings().api_key
            except Exception:
                secret = None
            print(f"\n[运行失败] {type(exc).__name__}: {_redact(message, secret)}\n")
            continue

        print(f"助手：{answer}\n")


if __name__ == "__main__":
    raise SystemExit(main())
