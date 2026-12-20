from __future__ import annotations

import ast
import json
import operator
from datetime import datetime
from functools import lru_cache
from typing import Any, Callable

from .config import PROJECT_ROOT
from .rag import load_text, split_text, vector_search

# 只允许这些运算，避免直接使用 eval 执行任意代码。
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def get_current_time() -> dict[str, Any]:
    """返回当前本地时间。"""
    now = datetime.now().astimezone()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return {
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": weekdays[now.weekday()],
        "timezone": str(now.tzinfo),
    }


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("指数过大")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("只支持数字、括号和 + - * / ** % 运算")


def calculate(expression: str) -> dict[str, Any]:
    """计算一个数学表达式。"""
    if len(expression) > 200:
        return {"error": "表达式太长，最多 200 个字符"}
    try:
        result = _eval_node(ast.parse(expression, mode="eval"))
    except Exception as exc:
        return {"error": f"无法计算：{type(exc).__name__}: {exc}"}
    return {"expression": expression, "result": result}


@lru_cache(maxsize=1)
def _library_chunks() -> tuple[str, ...]:
    text = load_text(PROJECT_ROOT / "data" / "library_rules.md")
    return tuple(split_text(text))


def _headings_of(chunk: str) -> list[str]:
    return [
        line.lstrip("#").strip()
        for line in chunk.splitlines()
        if line.startswith("#")
    ]


def search_library_rules(query: str, top_k: int = 2) -> dict[str, Any]:
    """在《星河图书馆借阅规则》中做向量检索，返回最相关的块和来源章节。"""
    query = query.strip()
    if not query:
        return {"error": "query 不能为空"}

    chunks = list(_library_chunks())
    results = vector_search(query, chunks, top_k=top_k)
    return {
        "query": query,
        "source": "星河图书馆借阅规则",
        "results": [
            {
                "chunk_index": result["chunk_index"] + 1,
                "score": round(result["score"], 4),
                "headings": _headings_of(result["text"]),
                "text": result["text"],
            }
            for result in results
        ],
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前本地的日期、时间和星期。用户问现在几点、今天几号、今天星期几时必须调用。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算一个数学表达式。只支持数字、括号以及 + - * / ** % 运算，例如 23*17。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，例如 23 * 17 或 (1 + 2) * 3。",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_library_rules",
            "description": (
                "在《星河图书馆借阅规则》中检索与问题最相关的段落。"
                "用户问开放时间、借阅数量、借期、续借、逾期赔偿、预约、"
                "馆内行为规范等问题时，先调用此工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要检索的问题，例如：最多能借几本书、罚金怎么算。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回几个最相关的块，默认 2，范围 1 到 3。",
                        "minimum": 1,
                        "maximum": 3,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "search_library_rules": search_library_rules,
}

_SCHEMA_BY_NAME = {schema["function"]["name"]: schema for schema in TOOL_SCHEMAS}


def execute_tool(
    name: str,
    raw_arguments: str | dict[str, Any] | None,
) -> dict[str, Any]:
    """校验模型给出的工具名和参数，执行工具，并把错误作为结果返回给模型。"""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"未知工具：{name}", "available_tools": sorted(TOOLS)}

    if isinstance(raw_arguments, dict):
        arguments = raw_arguments
    else:
        try:
            arguments = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            return {"error": f"工具参数不是合法 JSON：{exc}"}

    if not isinstance(arguments, dict):
        return {"error": "工具参数必须是 JSON 对象"}

    parameters = _SCHEMA_BY_NAME[name]["function"]["parameters"]
    properties: dict[str, Any] = parameters.get("properties", {})
    required: list[str] = parameters.get("required", [])

    missing = [key for key in required if key not in arguments]
    if missing:
        return {"error": f"缺少必填参数：{', '.join(missing)}"}

    unexpected = [key for key in arguments if key not in properties]
    if unexpected:
        return {
            "error": f"出现未定义参数：{', '.join(unexpected)}",
            "allowed_parameters": sorted(properties),
        }

    for key, value in arguments.items():
        spec = properties[key]
        expected_type = spec.get("type")
        if expected_type == "string" and not isinstance(value, str):
            return {"error": f"参数 {key} 必须是字符串"}
        if expected_type == "integer" and (
            not isinstance(value, int) or isinstance(value, bool)
        ):
            return {"error": f"参数 {key} 必须是整数"}
        if expected_type == "number" and (
            not isinstance(value, (int, float)) or isinstance(value, bool)
        ):
            return {"error": f"参数 {key} 必须是数字"}
        if expected_type == "boolean" and not isinstance(value, bool):
            return {"error": f"参数 {key} 必须是布尔值"}
        if expected_type in {"integer", "number"}:
            minimum = spec.get("minimum")
            maximum = spec.get("maximum")
            if minimum is not None and value < minimum:
                return {"error": f"参数 {key} 不能小于 {minimum}"}
            if maximum is not None and value > maximum:
                return {"error": f"参数 {key} 不能大于 {maximum}"}

    try:
        return tool(**arguments)
    except Exception as exc:  # 把工具异常也交给模型，让它有机会修正
        return {"error": f"工具执行失败：{type(exc).__name__}: {exc}"}
