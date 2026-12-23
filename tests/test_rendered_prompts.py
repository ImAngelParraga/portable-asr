import unittest
from unittest.mock import patch

import asr_server as server
from rendered_prompts import RenderedPrompts


class FakeServer:
    def __init__(self, cached=900, template_error=None):
        self.cached, self.template_error, self.requests = cached, template_error, []

    def __call__(self, path, payload, timeout):
        self.requests.append((path, payload))
        if path == "/apply-template":
            if self.template_error:
                raise self.template_error
            return {"prompt": "".join(f"<{m['role']}>{m['content']}" for m in payload["messages"]) + "<assistant>"}
        if path == "/completion":
            return {"content": "Hola.", "stop_type": "eos", "tokens_predicted": 3, "completion_probabilities": ["p"],
                    "timings": {"cache_n": self.cached, "prompt_n": 30}}
        return {"choices": [{"message": {"content": "Hola."}}]}

    @property
    def paths(self):
        return [path for path, _ in self.requests]


def payload(text, system="Rules"):
    return {"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "max_tokens": 9, "temperature": 0.0, "logprobs": True, "top_logprobs": 10, "grammar": "g",
            "chat_template_kwargs": {"enable_thinking": False}}


class RenderedPromptsTest(unittest.TestCase):
    def test_first_request_primes_and_later_ones_send_the_finished_prompt(self):
        fake = FakeServer()
        prompts = RenderedPrompts(fake)
        prompts.chat(payload("uno"), 5)
        result = prompts.chat(payload(" dos\n"), 5)
        self.assertEqual(fake.paths, ["/v1/chat/completions", "/apply-template", "/completion"])
        self.assertEqual(fake.requests[-1][1], {"prompt": "<system>Rules<user>dos<assistant>", "n_predict": 9,
                                                "temperature": 0.0, "n_probs": 10, "grammar": "g"})
        self.assertEqual(result["choices"][0], {"message": {"role": "assistant", "content": "Hola."},
                                                "finish_reason": "stop", "logprobs": {"content": ["p"]}})
        self.assertEqual(result["usage"], {"prompt_tokens": 930, "completion_tokens": 3,
                                           "prompt_tokens_details": {"cached_tokens": 900}})

    def test_lost_prefix_is_primed_again(self):
        fake = FakeServer(cached=0)
        prompts = RenderedPrompts(fake)
        for text in ("uno", "dos", "tres"):
            prompts.chat(payload(text), 5)
        self.assertEqual([path for path in fake.paths if path != "/apply-template"],
                         ["/v1/chat/completions", "/completion", "/v1/chat/completions"])

    def test_missing_template_endpoint_keeps_chat_completions(self):
        fake = FakeServer(template_error=OSError())
        prompts = RenderedPrompts(fake)
        for text in ("uno", "dos"):
            self.assertEqual(prompts.chat(payload(text), 5)["choices"][0]["message"]["content"], "Hola.")
        self.assertNotIn("/completion", fake.paths)

    def test_stored_prefixes_are_bounded(self):
        fake = FakeServer()
        prompts = RenderedPrompts(fake, max_prefixes=2)
        for system in ("a", "b", "c", "a"):
            prompts.chat(payload("uno", system), 5)
        self.assertEqual(fake.paths.count("/v1/chat/completions"), 4)

    def test_service_uses_it_only_for_local_cleanup_when_enabled(self):
        messages = [{"role": "user", "content": "hola"}]
        for enabled, provider, cleanup, expected in (
            (True, "local-llama", True, 1), (False, "local-llama", True, 0),
            (True, "openai-compatible", True, 0), (True, "local-llama", False, 0),
        ):
            with (
                self.subTest(enabled=enabled, provider=provider, cleanup=cleanup),
                patch.multiple(server, ASR_LLM_RENDERED_PROMPTS=enabled, ASR_POSTPROCESS_PROVIDER=provider),
                patch.object(server, "_ensure_llm_server"),
                patch.object(server, "_post_to_llm", return_value={}),
                patch.object(server._rendered_prompts, "chat", return_value={}) as rendered,
            ):
                server._llm_chat(messages, max_tokens=5, postprocess_mode=cleanup)
                self.assertEqual(rendered.call_count, expected)


if __name__ == "__main__":
    unittest.main()
