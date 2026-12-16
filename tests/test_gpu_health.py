import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import asr_server as server


class GpuHealthTest(unittest.TestCase):
    def test_v60_auto_enables_cuda_and_optional_engines(self):
        with patch.multiple(server, ASR_GPU_HEALTH_ENABLED=None, ASR_DEVICE="cpu",
                            ASR_QWEN_ENABLED=False, ASR_PARAKEET_ENABLED=False,
                            ASR_POSTPROCESS_ENABLED=False, ASR_GPU_WATCH_ENABLED=False):
            self.assertFalse(server._gpu_health_enabled())
            for key, value in (("ASR_DEVICE", "cuda"), ("ASR_QWEN_ENABLED", True),
                               ("ASR_PARAKEET_ENABLED", True), ("ASR_GPU_HEALTH_ENABLED", "1")):
                with self.subTest(key=key), patch.object(server, key, value):
                    self.assertTrue(server._gpu_health_enabled())
            with patch.multiple(server, ASR_POSTPROCESS_ENABLED=True,
                                ASR_POSTPROCESS_PROVIDER="local-llama",
                                ASR_LLM_CUDA_VISIBLE_DEVICES="0"):
                self.assertTrue(server._gpu_health_enabled())
                with patch.object(server, "ASR_POSTPROCESS_PROVIDER", "openai-compatible"):
                    self.assertFalse(server._gpu_health_enabled())
            with patch.multiple(server, ASR_DEVICE="cuda", ASR_GPU_HEALTH_ENABLED="0"):
                self.assertFalse(server._gpu_health_enabled())

    def test_v60_probe_distinguishes_failure_without_leaking_output(self):
        cases = [
            (subprocess.CompletedProcess([], 0, "580.196.07\n580.196.07\n", ""), {"status": "ok"}),
            (subprocess.CompletedProcess([], 1, "", "Failed to initialize NVML: Driver/library version mismatch"), {"status": "unavailable", "reason": "driver_mismatch"}),
            (subprocess.CompletedProcess([], 0, "", ""), {"status": "unavailable", "reason": "no_gpu"}),
            (subprocess.CompletedProcess([], 1, "", "private details"), {"status": "unavailable", "reason": "probe_failed"}),
            (subprocess.CompletedProcess([], 0, "invalid response", ""), {"status": "unavailable", "reason": "probe_failed"}),
            (PermissionError(), {"status": "unavailable", "reason": "probe_failed"}),
            (FileNotFoundError(), {"status": "unavailable", "reason": "nvidia_smi_missing"}),
            (subprocess.TimeoutExpired("nvidia-smi", 5), {"status": "unavailable", "reason": "probe_timeout"}),
        ]
        for outcome, expected in cases:
            with self.subTest(expected=expected), patch.object(
                server.subprocess, "run",
                **({"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}),
            ) as run:
                self.assertEqual(server._probe_gpu_health(), expected)
                self.assertEqual(run.call_args.kwargs["timeout"], 5)

    def test_v60_monitor_logs_only_changes_and_stops(self):
        stop = Mock()
        stop.is_set.side_effect = [False, False] * 4
        stop.wait.side_effect = [False, False, False, True]
        state = SimpleNamespace()
        bad = {"status": "unavailable", "reason": "driver_mismatch"}
        good = {"status": "ok"}
        with patch.object(server, "_probe_gpu_health", side_effect=[good, bad, bad, good]), patch("builtins.print") as log:
            server._gpu_health_watcher_loop(stop, state)
        self.assertEqual(state.gpu_health, good)
        self.assertEqual(log.call_count, 3)
        self.assertIn("driver_mismatch", str(log.call_args_list[1]))
        self.assertIn("ok", str(log.call_args_list[2]))
        self.assertEqual([call.args for call in stop.wait.call_args_list], [(60,)] * 4)

    def test_v60_monitor_disregards_probe_completed_after_shutdown(self):
        stop = Mock()
        stop.is_set.side_effect = [False, True]
        state = SimpleNamespace(gpu_health={"status": "checking"})
        with patch.object(server, "_probe_gpu_health", return_value={"status": "ok"}), patch("builtins.print") as log:
            server._gpu_health_watcher_loop(stop, state)
        self.assertEqual(state.gpu_health, {"status": "checking"})
        log.assert_not_called()
        stop.wait.assert_not_called()

    def test_v60_http_readiness_preserves_liveness(self):
        client = TestClient(server.app)
        for payload, status in [
            ({"status": "checking"}, 503),
            ({"status": "unavailable", "reason": "driver_mismatch"}, 503),
            ({"status": "ok"}, 200),
            ({"status": "skipped"}, 200),
        ]:
            with self.subTest(payload=payload), patch.object(server.app.state, "gpu_health", payload, create=True):
                response = client.get("/health/gpu")
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json(), payload)
                liveness = client.get("/health")
                self.assertEqual(liveness.status_code, 200)
                self.assertEqual(liveness.json(), {
                    "status": "ok", "model": server.ASR_MODEL_SIZE,
                    "default_model": server._enabled_engine_models()[server._default_engine()],
                    "device": server.ASR_DEVICE,
                })

    def test_v60_lifespan_owns_monitor(self):
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                patch.object(server, "_gpu_health_enabled", return_value=enabled),
                patch.object(server, "_gpu_watch_enabled", return_value=False),
                patch.object(server, "ASR_AUDIO_HISTORY_ENABLED", False),
                patch.object(server.threading, "Thread") as thread,
                patch.object(server, "_stop_whisper_worker"),
                patch.object(server, "_stop_qwen_worker"),
                patch.object(server, "_stop_parakeet_worker"),
                patch.object(server, "unload_model"),
                patch.object(server, "_stop_llm_server"),
            ):
                with TestClient(server.app) as client:
                    self.assertEqual(client.get("/health/gpu").json()["status"], "checking" if enabled else "skipped")
                    if enabled:
                        thread.assert_called_once()
                        self.assertIs(thread.call_args.kwargs["target"], server._gpu_health_watcher_loop)
                        stop = thread.call_args.kwargs["args"][0]
                        self.assertFalse(stop.is_set())
                        thread.return_value.start.assert_called_once()
                    else:
                        thread.assert_not_called()
                if enabled:
                    self.assertTrue(stop.is_set())
