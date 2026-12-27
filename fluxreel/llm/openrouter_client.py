"""LLM chat client — OpenRouter by default, any OpenAI-compatible endpoint via env.

Backend selection (first match wins):

1. ``LLM_BASE_URL``  — any OpenAI-compatible ``/v1`` endpoint, e.g.
   ``http://127.0.0.1:10100/v1`` (llama.cpp / micro-vllm / micro-sglang / vLLM).
   Sent to ``{LLM_BASE_URL}/chat/completions`` with ``LLM_API_KEY``
   (default ``sk-local`` — local servers ignore it).
2. ``OPENROUTER_API_KEY`` — https://openrouter.ai/api/v1/chat/completions.

``MODEL`` selects the model in both cases.
"""

import os

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def is_local_endpoint() -> bool:
    """True when an OpenAI-compatible local/self-hosted endpoint is configured."""
    return bool(os.getenv("LLM_BASE_URL"))


def llm_endpoint() -> tuple[str, dict]:
    """Return (url, headers) for the configured chat-completions backend."""
    base = os.getenv("LLM_BASE_URL")
    if base:
        base = base.rstrip("/")
        # Accept both "http://host:port" and "http://host:port/v1"
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        key = os.getenv("LLM_API_KEY", "sk-local")
        return f"{base}/chat/completions", {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise Exception(
            "No LLM backend configured. Set LLM_BASE_URL (OpenAI-compatible server, "
            "e.g. http://127.0.0.1:10100/v1) or OPENROUTER_API_KEY."
        )
    return OPENROUTER_URL, {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def call_llm(messages, model=None, max_tokens=None, debug=False, api_key=None):
    """Call the configured chat-completions backend and return the response text.

    Args:
        messages: Chat messages.
        model: Model name (default: $MODEL env var).
        max_tokens: Max tokens in response.
        debug: If True, print debug info.
        api_key: Overrides the API key (OpenRouter only; ignored for local endpoints).

    Returns:
        Response text content.
    """
    if model is None:
        model = os.getenv("MODEL")
    if not model:
        raise Exception(
            "MODEL not specified. Set MODEL env var or pass model= parameter."
        )

    url, headers = llm_endpoint()
    if api_key and "openrouter.ai" in url:
        headers = {**headers, "Authorization": f"Bearer {api_key}"}

    data = {"model": model, "messages": messages}
    if max_tokens is not None:
        data["max_tokens"] = max_tokens

    if debug:
        print(f"  LLM: POST {url} model={model}")

    resp = requests.post(url, headers=headers, json=data, timeout=(5, 300))
    if not resp.ok:
        raise Exception(
            f"LLM API error ({url}): HTTP {resp.status_code}\n{resp.text[:1000]}"
        )

    body = resp.json()
    msg = body.get("choices", [{}])[0].get("message", {})
    content = msg.get("content") or msg.get("reasoning") or ""
    if not content:
        raise Exception(f"Empty response from model {model}")
    return content.strip()


# Backwards-compatible alias (older code imports the OpenRouter name).
call_openrouter_api_with_messages = call_llm
