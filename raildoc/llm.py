"""LLM factory: one place that decides which model the agent talks to.

Swapping providers is a config change (.env), never a code change.
"""

from __future__ import annotations

from .config import Settings


def build_llm(settings: Settings):
    if settings.llm_provider == "ollama":
        from llama_index.llms.ollama import Ollama

        return Ollama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            request_timeout=300.0,   # local models on CPU can be slow
            context_window=8192,
            temperature=0.1,         # low temperature: factual, repeatable answers
        )
    if settings.llm_provider == "openai_compatible":
        from llama_index.llms.openai_like import OpenAILike

        return OpenAILike(
            model=settings.llm_model,
            api_base=settings.openai_api_base,
            api_key=settings.openai_api_key,
            is_chat_model=True,
            is_function_calling_model=True,
            context_window=32000,
            temperature=0.1,
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")
