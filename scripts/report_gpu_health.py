#!/usr/bin/env python3
"""Report cached ASR GPU readiness to an optional Healthchecks.io check."""

import json
import os
import re
import urllib.error
import urllib.request

LOCAL_HEALTH_URL = "http://127.0.0.1:9000/health/gpu"
HEALTHCHECKS_URL = re.compile(
    r"https://hc-ping\.com/[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}/?"
)
GPU_FAILURE_REASONS = {
    "driver_mismatch", "nvidia_smi_missing", "no_gpu", "probe_failed", "probe_timeout",
}


def inspect_gpu(url: str) -> str | None:
    """Return a sanitized status, or None while the ASR service is unreachable/starting."""
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            status_code = response.status
            body = response.read(4096)
    except urllib.error.HTTPError as response:
        with response:
            status_code = response.code
            try:
                body = response.read(4096)
            except OSError:
                return None
    except OSError:
        return None

    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError):
        return "invalid_health_response"
    if not isinstance(payload, dict):
        return "invalid_health_response"
    status = payload.get("status")
    if status_code == 200 and status == "ok":
        return "ok"
    if status_code == 503 and status == "checking":
        return None
    if status_code == 200 and status == "skipped":
        return "gpu_monitor_disabled"
    if status_code == 503 and status == "unavailable":
        reason = payload.get("reason")
        if isinstance(reason, str) and reason in GPU_FAILURE_REASONS:
            return reason
        return "gpu_unavailable"
    return "invalid_health_response"


def report_status(ping_url: str, status: str) -> bool:
    endpoint = ping_url.rstrip("/") + ("" if status == "ok" else "/fail")
    request = urllib.request.Request(endpoint, data=status.encode("ascii"), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            # Some rejected pings return HTTP 200 with a different response body.
            return response.status == 200 and response.read(32).strip() == b"OK"
    except OSError:
        return False


def main() -> int:
    ping_url = os.environ.get("ASR_HEALTHCHECKS_PING_URL", "")
    if not HEALTHCHECKS_URL.fullmatch(ping_url):
        print("Healthchecks.io UUID ping URL is missing or invalid.")
        return 1
    status = inspect_gpu(os.environ.get("ASR_GPU_HEALTH_URL", LOCAL_HEALTH_URL))
    if status is None:
        print("ASR is unreachable or still checking GPU; withholding heartbeat.")
        return 0
    if not report_status(ping_url, status):
        print("Healthchecks.io did not acknowledge the heartbeat.")
        return 1
    print(f"Healthchecks.io acknowledged ASR GPU status: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
