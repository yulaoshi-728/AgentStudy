from __future__ import annotations

import sys
import time

from agent_learning.config import get_settings
from agent_learning.llm import complete


def _redact(text: str, secret: str | None) -> str:
    if secret:
        text = text.replace(secret, "***")
    return text


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    try:
        settings = get_settings()
    except Exception as exc:
        print(f"[配置错误] {exc}")
        return 1

    print(f"API: {settings.base_url} | 模型: {settings.model}（Key 已读取，不显示）")
    print("正在调用模型，请稍等……")

    started = time.perf_counter()
    try:
        response = complete(
            [
                {"role": "system", "content": "你是一个简洁、诚实的中文助手。"},
                {"role": "user", "content": "请只回答五个字：环境已连通。"},
            ]
        )
    except Exception as exc:
        print(f"[调用失败] {type(exc).__name__}: {_redact(str(exc), settings.api_key)}")
        print("排查顺序：")
        print("  1. .env 是否存在，LLM_API_KEY 是否填对；")
        print("  2. LLM_BASE_URL 和 LLM_MODEL 是否匹配；")
        print("  3. 账号是否有余额、网络能否访问该 API。")
        return 1

    elapsed = time.perf_counter() - started
    content = (response.choices[0].message.content or "").strip()
    usage = getattr(response, "usage", None)
    model = getattr(response, "model", settings.model)

    print(f"回复：{content or '(空响应)'}")
    print(f"耗时：{elapsed:.2f}s | 模型：{model}")
    if usage:
        print(
            f"tokens：prompt={usage.prompt_tokens}, "
            f"completion={usage.completion_tokens}, total={usage.total_tokens}"
        )
    if "环境已连通" not in content:
        print("提示：API 已经返回，但模型没有按要求只回答“环境已连通”，不影响连通性判断。")
    print("成功：API 连通。第一步完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
