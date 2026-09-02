"""Model registry and API clients for OrgFidelity experiments.

Keys are loaded from workspace .secrets/*.env (never committed).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

WORKSPACE = os.path.expanduser("~/.openclaw/workspace")


def load_env_file(path: str) -> dict:
    d = {}
    if not os.path.exists(path):
        return d
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            d[k] = v.strip()
    return d


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str  # "deepseek" | "modelscope"
    model_id: str
    base_url: str
    api_key: str
    max_tokens: int = 1500
    default_temp: float = 0.4

    @property
    def display(self) -> str:
        return self.name


def _deepseek_spec(name: str, model_id: str) -> ModelSpec:
    e = load_env_file(os.path.join(WORKSPACE, ".secrets", "deepseek.env"))
    return ModelSpec(
        name=name,
        provider="deepseek",
        model_id=model_id,
        base_url=e.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        api_key=e.get("DEEPSEEK_API_KEY", ""),
    )


MODELS: dict[str, ModelSpec] = {
    "deepseek-flash": _deepseek_spec("deepseek-flash", "deepseek-v4-flash"),
    "deepseek-pro": _deepseek_spec("deepseek-pro", "deepseek-v4-pro"),
    "qwen-27b": ModelSpec(
        name="qwen-27b",
        provider="modelscope",
        model_id="Qwen/Qwen3.8-27B",
        base_url="https://api-inference.modelscope.cn/v1",
        api_key="ms-560f6821-e13d-4ca8-add9-bd697e08faf2",
    ),
}


@lru_cache(maxsize=None)
def get_client(provider: str):
    from openai import OpenAI

    spec = [m for m in MODELS.values() if m.provider == provider][0]
    return OpenAI(api_key=spec.api_key, base_url=spec.base_url)


def list_models() -> list[str]:
    return sorted(MODELS.keys())
