from __future__ import annotations

import json
from typing import Any

from .llm import complete
from .tools import TOOL_SCHEMAS, execute_tool

SYSTEM_PROMPT = """你是一个简洁、诚实的中文助手。
规则：
1. 用户问当前时间、日期、星期时，必须调用 get_current_time。
2. 用户要求数学计算时，必须调用 calculate，不要自己心算。
3. 用户问《星河图书馆借阅规则》相关问题（开放时间、借阅数量、借期、续借、逾期赔偿、预约、馆内行为规范等）时，必须先调用 search_library_rules 检索，不要凭记忆回答。
4. 回答图书馆规则问题时，只能依据 search_library_rules 返回的 results。答案末尾用“来源：<章节名>”标注来源。如果 results 为空或没有直接依据，就回答“在《星河图书馆借阅规则》中没有找到相关说明”，不要编造。
5. 工具返回 error 时，如实说明原因，不要编造结果。
6. 拿到工具结果后，用简洁中文回答。
7. 记住对话历史里用户告诉你的信息；后续被问到时直接使用，不要重复询问。
"""

MAX_STEPS = 6


def _assistant_message(message: Any) -> dict[str, Any]:
    """把 SDK 的 message 对象转成下一轮可以传回模型的字典。"""
    payload: dict[str, Any] = {
        "role": "assistant",
        "content": message.content or "",
    }
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            }
            for call in message.tool_calls
        ]
    return payload


class AgentSession:
    """保存 messages 的多轮对话。

    模型本身不记得上一次调用；它能“记住”的东西，只有这次请求里
    messages 列表的内容。所以只要我们不把 messages 清空，它就拥有了记忆。
    """

    def __init__(self, max_steps: int = MAX_STEPS) -> None:
        self.max_steps = max_steps
        self.messages: list[dict[str, Any]] = []
        self.reset()

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def ask(self, user_query: str) -> str:
        self.messages.append({"role": "user", "content": user_query})

        for step in range(1, self.max_steps + 1):
            response = complete(
                self.messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                timeout=60,
            )
            message = response.choices[0].message
            tool_calls = message.tool_calls or []

            if not tool_calls:
                answer = (message.content or "").strip()
                self.messages.append({"role": "assistant", "content": answer})
                return answer

            print(f"\n[第 {step} 步] 模型决定调用 {len(tool_calls)} 个工具")
            self.messages.append(_assistant_message(message))

            for call in tool_calls:
                name = call.function.name
                raw_arguments = call.function.arguments or "{}"
                print(f"  调用：{name}({raw_arguments})")

                result = execute_tool(name, raw_arguments)
                print(f"  返回：{json.dumps(result, ensure_ascii=False)[:500]}")

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        fallback = f"达到最大步数 {self.max_steps}，模型仍未给出最终回答。"
        self.messages.append({"role": "assistant", "content": fallback})
        return fallback


def run_agent(user_query: str, *, max_steps: int = MAX_STEPS) -> str:
    """单次问答入口，保留给 tool_loop 脚本使用。"""
    return AgentSession(max_steps=max_steps).ask(user_query)
