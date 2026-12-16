import contextlib
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import asr_server


class DefaultEngineTest(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.multiple(
            asr_server, ASR_BEARER_TOKEN="test-token", ASR_DEFAULT_ENGINE="auto",
            ASR_PARAKEET_ENABLED=True, ASR_PARAKEET_MODEL_ID="parakeet-ultra",
            ASR_QWEN_ENABLED=True, ASR_QWEN_MODEL_ID="qwen3-asr-1.7b",
            ASR_STOP_LLM_FOR_TRANSCRIPTION=False, ASR_PARAKEET_STOP_LLM_FOR_TRANSCRIPTION=False,
            ASR_AUDIO_HISTORY_ENABLED=False, ASR_POSTPROCESS_ENABLED=False,
        ))
        self.client = TestClient(asr_server.app)

    def upload(self, **data):
        return self.client.post(
            "/v1/audio/transcriptions", headers={"Authorization": "Bearer test-token"},
            files={"file": ("recording.wav", b"audio", "audio/wav")}, data={"language": "es", **data},
        )

    def test_v63_auto_prefers_parakeet_without_explicit_engine(self):
        for model in (None, "", "large-v3-turbo", "gpt-4o-transcribe"):
            self.assertEqual(asr_server._transcription_engine(model), "parakeet")
        self.assertEqual(asr_server._transcription_engine("whisper-1"), "whisper")
        self.assertEqual(asr_server._transcription_engine("qwen3-asr-1.7b"), "qwen")

    def test_v63_auto_keeps_whisper_when_parakeet_disabled(self):
        with patch.object(asr_server, "ASR_PARAKEET_ENABLED", False):
            for model in (None, "", "legacy-name", "whisper-1"):
                self.assertEqual(asr_server._transcription_engine(model), "whisper")

    def test_v63_explicit_default_engine(self):
        for engine in ("whisper", "qwen", "parakeet"):
            with patch.object(asr_server, "ASR_DEFAULT_ENGINE", engine):
                self.assertEqual(asr_server._transcription_engine(None), engine)
                self.assertEqual(asr_server._transcription_engine("whisper-1"), "whisper")

    def test_v63_unknown_or_disabled_default_fails_startup(self):
        for default, overrides in (("parakeet", {"ASR_PARAKEET_ENABLED": False}),
                                   ("qwen", {"ASR_QWEN_ENABLED": False}),
                                   ("parakeet-ultra", {})):
            with (
                self.subTest(default=default),
                patch.multiple(asr_server, ASR_DEFAULT_ENGINE=default, **overrides),
                patch.object(asr_server.threading, "Thread") as thread,
                self.assertRaisesRegex(ValueError, "ASR_DEFAULT_ENGINE"),
            ):
                with TestClient(asr_server.app):
                    pass
            thread.assert_not_called()

    def test_v63_request_without_model_runs_default_and_health_reports_it(self):
        with (
            patch.object(asr_server, "_run_parakeet_transcription", return_value=(["Hola"], {})) as parakeet,
            patch.object(asr_server, "_run_transcription", return_value=(["Hola"], {})) as whisper,
            patch.object(asr_server, "_start_parakeet_worker_locked") as start,
        ):
            self.assertEqual(self.client.get("/health").json()["default_model"], "parakeet-ultra")
            start.assert_not_called()
            self.assertEqual(self.upload().json()["text"], "Hola")
            parakeet.assert_called_once()
            whisper.assert_not_called()
            self.assertEqual(self.upload(model="whisper-1").status_code, 200)
            whisper.assert_called_once()
            parakeet.assert_called_once()


if __name__ == "__main__":
    unittest.main()
