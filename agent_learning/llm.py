from __future__ import annotations

from typing import Any

from openai import OpenAI

from .config import Settings, get_settings


def make_client(settings: Settings | None = None) -> OpenAI:
    settings = settings or get_settings()
    return OpenAI(api_key=settings.api_key, base_url=settings.base_url)


def complete(
    messages: list[dict[str, Any]],
    *,
    settings: Settings | None = None,
    model: str | None = None,
    temperature: float | None = None,
    **kwargs: Any,
) -> Any:
    """调用 Chat Completions；额外参数（如 tools、response_format）通过 kwargs 传入。"""
    settings = settings or get_settings()
    client = make_client(settings)
    return client.chat.completions.create(
        model=model or settings.model,
        messages=messages,
        temperature=settings.temperature if temperature is None else temperature,
        **kwargs,
    )
