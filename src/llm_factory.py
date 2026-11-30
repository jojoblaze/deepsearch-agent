from __future__ import annotations
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from config import Settings


def default_llm_factory(app_settings: Settings) -> ChatOpenAI:
    if not app_settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required to synthesize results.")
    return ChatOpenAI(
        base_url=app_settings.model_api_base_url,
        model=app_settings.openai_model,
        api_key=app_settings.openai_api_key,
        request_timeout=app_settings.model_timeout_seconds,
        max_retries=app_settings.model_max_retries,
    )