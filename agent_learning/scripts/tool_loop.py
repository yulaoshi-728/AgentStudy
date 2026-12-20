from __future__ import annotations

import argparse

from agent_learning.agent import run_agent
from agent_learning.config import get_settings

DEFAULT_QUERY = "现在几点？顺便帮我算一下 23 * 17 等于多少？"


def main() -> int:
    parser = argparse.ArgumentParser(description="手写 function calling 循环演示")
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    args = parser.parse_args()

    print(f"用户：{args.query}")
    try:
        answer = run_agent(args.query)
    except Exception as exc:
        message = str(exc)
        try:
            secret = get_settings().api_key
        except Exception:
            secret = None
        if secret:
            message = message.replace(secret, "***")
        print(f"\n[运行失败] {type(exc).__name__}: {message}")
        return 1

    print(f"\n助手：{answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
