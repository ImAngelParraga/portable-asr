import contextlib
import io
import json
import os
import unittest
import urllib.error
from unittest.mock import Mock, patch

from scripts import report_gpu_health as reporter


PING_URL = "https://hc-ping.com/00000000-0000-0000-0000-000000000000"


def response(code, payload):
    body = io.BytesIO(json.dumps(payload).encode())
    if code >= 400:
        return urllib.error.HTTPError("http://localhost", code, "", {}, body)
    result = Mock(status=code, read=body.read)
    result.__enter__ = Mock(return_value=result)
    result.__exit__ = Mock(return_value=False)
    return result


class HealthchecksReporterTest(unittest.TestCase):
    def test_v62_health_status_mapping(self):
        cases = [
            (200, {"status": "ok"}, "ok"),
            (503, {"status": "unavailable", "reason": "driver_mismatch"}, "driver_mismatch"),
            (503, {"status": "unavailable", "reason": "private host details"}, "gpu_unavailable"),
            (503, {"status": "checking"}, None),
            (200, {"status": "skipped"}, "gpu_monitor_disabled"),
            (404, {"status": "ok"}, "invalid_health_response"),
            (200, [], "invalid_health_response"),
        ]
        for code, payload, expected in cases:
            with self.subTest(code=code, payload=payload):
                result = response(code, payload)
                args = {"side_effect": result} if code >= 400 else {"return_value": result}
                with patch.object(reporter.urllib.request, "urlopen", **args):
                    self.assertEqual(reporter.inspect_gpu(reporter.LOCAL_HEALTH_URL), expected)

    def test_v62_connection_failure_withholds_heartbeat(self):
        with (
            patch.dict(os.environ, {"ASR_HEALTHCHECKS_PING_URL": PING_URL}, clear=True),
            patch.object(reporter.urllib.request, "urlopen", side_effect=urllib.error.URLError("private host")) as fetch,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(reporter.main(), 0)
            fetch.assert_called_once_with(reporter.LOCAL_HEALTH_URL, timeout=5)
            self.assertNotIn("private host", output.getvalue())

    def test_v62_reports_success_or_failure_without_sending_raw_health_data(self):
        for status, suffix in [("ok", ""), ("driver_mismatch", "/fail")]:
            result = Mock(status=200, read=Mock(return_value=b"OK"))
            result.__enter__ = Mock(return_value=result)
            result.__exit__ = Mock(return_value=False)
            with (
                self.subTest(status=status),
                patch.object(reporter.urllib.request, "urlopen", return_value=result) as fetch,
            ):
                self.assertTrue(reporter.report_status(PING_URL, status))
                request = fetch.call_args.args[0]
                self.assertEqual(request.full_url, PING_URL + suffix)
                self.assertEqual(request.data, status.encode())
                self.assertEqual(request.get_method(), "POST")
                self.assertEqual(fetch.call_args.kwargs["timeout"], 5)

    def test_v62_rejected_ping_does_not_claim_success(self):
        result = Mock(status=200, read=Mock(return_value=b"not found"))
        result.__enter__ = Mock(return_value=result)
        result.__exit__ = Mock(return_value=False)
        with patch.object(reporter.urllib.request, "urlopen", return_value=result):
            self.assertFalse(reporter.report_status(PING_URL, "ok"))

    def test_v62_main_reports_failure_and_recovery_without_exposing_ping_url(self):
        for code, payload, suffix in [
            (503, {"status": "unavailable", "reason": "driver_mismatch"}, "/fail"),
            (200, {"status": "ok"}, ""),
        ]:
            accepted = Mock(status=200, read=Mock(return_value=b"OK"))
            accepted.__enter__ = Mock(return_value=accepted)
            accepted.__exit__ = Mock(return_value=False)
            with (
                self.subTest(code=code),
                patch.dict(os.environ, {"ASR_HEALTHCHECKS_PING_URL": PING_URL}, clear=True),
                patch.object(reporter.urllib.request, "urlopen",
                             side_effect=[response(code, payload), accepted]) as fetch,
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(reporter.main(), 0)
                self.assertEqual(fetch.call_count, 2)
                request = fetch.call_args_list[-1].args[0]
                self.assertEqual(request.full_url, PING_URL + suffix)
                self.assertNotIn(PING_URL, output.getvalue())

    def test_v62_invalid_credential_does_not_fetch_or_log_secret(self):
        secret = "invalid-private-url"
        with (
            patch.dict(os.environ, {"ASR_HEALTHCHECKS_PING_URL": secret}, clear=True),
            patch.object(reporter.urllib.request, "urlopen") as fetch,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(reporter.main(), 1)
            fetch.assert_not_called()
            self.assertNotIn(secret, output.getvalue())
