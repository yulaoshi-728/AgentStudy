from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    temperature: float


def get_settings() -> Settings:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "缺少 LLM_API_KEY。请把 .env.example 复制为 .env，"
            "并将 LLM_API_KEY 换成你的 API Key。"
        )

    try:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
    except ValueError as exc:
        raise RuntimeError("LLM_TEMPERATURE 必须是数字，例如 0 或 0.2。") from exc

    return Settings(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip().rstrip("/"),
        model=os.getenv("LLM_MODEL", "deepseek-chat").strip(),
        temperature=temperature,
    )
