"""Reuse llama-server's rendered chat template for requests that differ only in their last message."""

import json
from collections.abc import Callable


_PLACEHOLDER = "@@LAST-MESSAGE@@"


class RenderedPrompts:
    """Send repeated chat requests as ready-made prompts, which saves templating and a state checkpoint per call.

    The first request with a given prefix goes through chat completions, so the server checkpoints that prefix.
    Later ones rely on the checkpoint. When the server lost it, the prefix is forgotten and starts over.
    """

    def __init__(self, post: Callable[[str, dict, float], dict], max_prefixes: int = 8):
        self._post = post
        self._max_prefixes = max_prefixes
        self._templates: dict[str, tuple[str, str]] = {}

    def chat(self, payload: dict, timeout: float) -> dict:
        messages = payload["messages"]
        options = {"chat_template_kwargs": payload.get("chat_template_kwargs", {})}
        key = json.dumps([messages[:-1], options], ensure_ascii=False)
        template = self._templates.get(key)
        if template is None:
            result = self._post("/v1/chat/completions", payload, timeout)
            self._remember(key, messages, options, timeout)
            return result
        before, after = template
        result = self._post(
            "/completion", _completion_payload(payload, before + messages[-1]["content"].strip() + after), timeout
        )
        timings = result.get("timings", {})
        if timings.get("cache_n", 0) < timings.get("prompt_n", 0):
            self._templates.pop(key, None)
        return _as_chat_result(result)

    def _remember(self, key: str, messages: list[dict], options: dict, timeout: float) -> None:
        try:
            rendered = self._post("/apply-template", {
                "messages": [*messages[:-1], {**messages[-1], "content": _PLACEHOLDER}], **options,
            }, timeout)["prompt"]
        except (OSError, KeyError, ValueError):
            return
        before, found, after = rendered.partition(_PLACEHOLDER)
        if found:
            if len(self._templates) >= self._max_prefixes:
                self._templates.pop(next(iter(self._templates)), None)
            self._templates[key] = (before, after)


def _completion_payload(payload: dict, prompt: str) -> dict:
    renamed = {"max_tokens": "n_predict", "top_logprobs": "n_probs"}
    dropped = {"messages", "model", "logprobs", "chat_template_kwargs"}
    return {"prompt": prompt, **{renamed.get(key, key): value for key, value in payload.items() if key not in dropped}}


def _as_chat_result(result: dict) -> dict:
    timings = result.get("timings", {})
    choice = {
        "message": {"role": "assistant", "content": result["content"]},
        "finish_reason": "length" if result.get("stop_type") == "limit" else "stop",
    }
    if "completion_probabilities" in result:
        choice["logprobs"] = {"content": result["completion_probabilities"]}
    return {
        "choices": [choice],
        "timings": timings,
        "usage": {
            "prompt_tokens": timings.get("cache_n", 0) + timings.get("prompt_n", 0),
            "completion_tokens": result.get("tokens_predicted"),
            "prompt_tokens_details": {"cached_tokens": timings.get("cache_n", 0)},
        },
    }
