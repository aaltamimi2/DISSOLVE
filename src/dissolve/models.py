"""The language models a session can use, by the short names the person types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    label: str
    model: str
    env_var: str
    usage: str
    base_url: str | None = None


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# The default since 2026-11-10: in the 97-question agent benchmark DeepSeek V4.1 Flash passed 187 of 194 runs (Claude
# Haiku 5.5 188, Gemini 3.8 Flash 186) at $0.54-0.56 per 100 questions (Haiku $1.7-1.8, Gemini $8.1-8.3). It keeps the
# 128k fallback window it was benchmarked at.
MODELS = {
    "openrouter-deepseek-flash": ModelSpec(
        "DeepSeek V4.1 Flash · OpenRouter", "openai:deepseek/deepseek-v4.1-flash", "OPENROUTER_API_KEY",
        "Default · via OpenRouter", OPENROUTER_BASE_URL,
    ),
    # The site's only model since 2026-11-10 (owner): GPT-6 Luna passed 180 of 194 benchmark runs at $0.55-0.62 per 100
    # questions, DeepSeek's cost, and in two runs of the CBE 562 design question it kept to the chat's common-solvent
    # list where DeepSeek had widened to all solvents on its own. Same id, key and base URL as the benchmark arm.
    "openrouter-gpt-luna": ModelSpec(
        "GPT-6 Luna · OpenRouter", "openai:openai/gpt-6-luna", "OPENROUTER_API_KEY",
        "Via OpenRouter", OPENROUTER_BASE_URL,
    ),
    "openrouter-gemini-flash": ModelSpec(
        "Gemini 3.8 Flash · OpenRouter", "openai:google/gemini-3.8-flash", "OPENROUTER_API_KEY",
        "Via OpenRouter", OPENROUTER_BASE_URL,
    ),
    "gemini-flash": ModelSpec(
        "Gemini 3.5 Flash", "google_genai:gemini-3.5-flash", "GOOGLE_API_KEY",
        "Stronger tool reasoning",
    ),
    "gemini-flash-lite": ModelSpec(
        "Gemini 3.1 Flash Lite", "google_genai:gemini-3.1-flash-lite", "GOOGLE_API_KEY",
        "Budget mode",
    ),
    "gemini-pro": ModelSpec(
        "Gemini 3.1 Pro", "google_genai:gemini-3.1-pro-preview", "GOOGLE_API_KEY",
        "Highest detail · slowest",
    ),
    "claude-sonnet": ModelSpec(
        "Claude Sonnet 4.6", "anthropic:claude-sonnet-4-6", "ANTHROPIC_API_KEY",
        "General reasoning",
    ),
    "muse-spark": ModelSpec(
        "Meta Muse Spark 1.3", "openai:muse-spark-1.3", "META_MUSE_API_KEY",
        "Reasoning model · Meta API", "https://api.meta.ai/v1",
    ),
}
MODEL_ALIASES = {
    "gemini": "gemini-flash", "claude": "claude-sonnet", "muse": "muse-spark", "openrouter": "openrouter-deepseek-flash",
    "deepseek": "openrouter-deepseek-flash", "luna": "openrouter-gpt-luna",
}
DEFAULT_MODEL = "openrouter-deepseek-flash"


def resolve_model(alias: str) -> tuple[str, ModelSpec]:
    key = MODEL_ALIASES.get(alias, alias)
    if key not in MODELS:
        raise ValueError(f"Unknown model alias: {alias}")
    return key, MODELS[key]
