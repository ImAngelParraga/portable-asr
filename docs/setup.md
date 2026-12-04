# Deploy on a new machine

Use Ubuntu/Debian with systemd for the provided service installer. Other systems can run the foreground [quickstart](../README.md#quickstart). Start with CPU transcription; add acceleration and cleanup after one real recording succeeds.

## Persistent service

From a fresh checkout, install the prerequisites and select a profile:

```bash
sudo apt update
sudo apt install git python3 python3-venv
sudo env ASR_ENV_SOURCE=config/profiles/cpu.env.example ./scripts/install-service.sh
curl --fail http://127.0.0.1:9000/health
```

The installer installs Python dependencies into `/opt/portable-asr/venv`, creates a private `/opt/portable-asr/asr.env`, replaces `change-me` with a random bearer token, and enables `portable-asr.service`. By default it runs as the account invoking sudo. Read the token locally with `sudoedit /opt/portable-asr/asr.env` and enter it into each client. Do not post the environment file in support requests.

The service stores temporary uploads in a private directory under its installation path (by default `/opt/portable-asr/tmp`). It removes each temporary upload when the request finishes.

Custom paths and accounts are optional. Create the service account and group first, then pass options **after sudo**, so its environment filtering does not drop them:

```bash
sudo env ASR_DIR=/opt/portable-asr SERVICE_NAME=portable-asr \
  SERVICE_USER=asr SERVICE_GROUP=asr \
  ASR_ENV_SOURCE=config/profiles/cpu.env.example ./scripts/install-service.sh
```

Re-running the installer updates code and dependencies while preserving an existing env file. To change profiles on an existing installation, edit its env file explicitly and restart; the profile source does not overwrite existing settings.

```bash
sudo systemctl restart portable-asr
sudo systemctl status portable-asr
sudo journalctl -u portable-asr -n 50 --no-pager
```

First inference downloads weights. Test a real recording before relying on the service, and allow a longer client timeout for that first request.

## Reach it from another device

The default `ASR_LISTEN_HOST=127.0.0.1` accepts only local connections. For a phone or another PC, put a TLS reverse proxy on the server with a certificate trusted by the client, forwarding to `http://127.0.0.1:9000`. Enter `https://asr.example.com` as the client's base URL and keep the bearer token enabled. Replace the example domain with one you control and configure its DNS and certificate; this repository does not provision them.

Alternatively, for a private network deployment, set `ASR_LISTEN_HOST` to the desired interface address, restrict port 9000 in the firewall to your clients, and provide HTTPS before using an Android release APK. `0.0.0.0` binds every IPv4 interface; it is not a client URL. A VPN does not by itself turn an HTTP URL into HTTPS.

## Add CUDA or cleanup

For CUDA, install a supported NVIDIA driver and confirm `nvidia-smi` works. Use the single-GPU profile on a fresh install or edit `ASR_DEVICE=cuda`, `ASR_COMPUTE_TYPE=float16`, and `ASR_MODEL_SIZE=large-v3` in the existing env. The installer sets library paths for the pip-installed CUDA runtime; manual launches must follow the [faster-whisper library guidance](https://github.com/SYSTRAN/faster-whisper#gpu).

### GPU readiness monitoring

`GET /health` remains a liveness check. For NVIDIA readiness, use:

```bash
curl -fsS http://127.0.0.1:9000/health/gpu
```

The service checks `nvidia-smi` at startup and every 60 seconds, with a
five-second timeout, without loading models or interrupting inference. The
cached endpoint returns HTTP 200 with `status: ok` when the driver responds,
or HTTP 503 with `status: unavailable` and a reason such as
`driver_mismatch`, `probe_timeout`, `nvidia_smi_missing`, or `no_gpu`.
During the first check it returns HTTP 503 with `status: checking`.
Initial status and subsequent changes are logged to the service journal.

Monitoring enables automatically for CUDA transcription, enabled Qwen or
Parakeet, GPU arbitration, or explicitly configured local CUDA cleanup.
Set `ASR_GPU_HEALTH_ENABLED=1` to force it on for other GPU configurations, or
`0` to disable it. Disabled monitoring returns HTTP 200 with `status: skipped`.
This checks driver availability, not model loading, GPU memory, or transcript
quality. It does not restart services, reboot the host, or send notifications.
After a driver mismatch, reboot when safe and verify a real transcription.

### Optional external alerts through Healthchecks.io

The independent reporter uses the cached GPU endpoint, so no extra model
loads or GPU probes occur. Create a [Healthchecks.io check](https://healthchecks.io/docs/configuring_checks/)
with period **1 minute**, grace time **2 minutes**, and enable notifications
through [Telegram](https://healthchecks.io/integrations/telegram/) or email.
Use the default UUID ping URL, not a management API key. Enable POST-only
pings in the check's filtering settings if desired.

Install the optional user units on a Linux host with a persistent user systemd
manager (enable linger for the service account if necessary):

```bash
install -d -m 0700 "$HOME/.config/portable-asr"
install -d "$HOME/.local/libexec/portable-asr" "$HOME/.config/systemd/user"
install -m 0755 scripts/report_gpu_health.py "$HOME/.local/libexec/portable-asr/"
install -m 0644 systemd/portable-asr-healthchecks.service.example \
  "$HOME/.config/systemd/user/portable-asr-healthchecks.service"
install -m 0644 systemd/portable-asr-healthchecks.timer.example \
  "$HOME/.config/systemd/user/portable-asr-healthchecks.timer"
```

Create `~/.config/portable-asr/healthchecks.env` with mode `0600` and set
`ASR_HEALTHCHECKS_PING_URL` to the private ping URL. Do not put this
credential in Git, command-line arguments, logs or public documentation.
The local probe defaults to `http://127.0.0.1:9000/health/gpu`; set
`ASR_GPU_HEALTH_URL` in the same file if your ASR port differs.

```bash
systemctl --user daemon-reload
systemctl --user start portable-asr-healthchecks.service
systemctl --user enable --now portable-asr-healthchecks.timer
journalctl --user -u portable-asr-healthchecks.service -n 10 --no-pager
```

The reporter sends only a short health status (not the response body or
transcription data). A GPU failure sends an explicit failure signal; a
subsequent healthy signal resolves the alert. While ASR is starting or
unreachable, no success is sent; the external service alerts after the
configured period plus grace time. A full host or internet outage is
detected the same way. No inbound exposure is required. This does not
verify the phone-to-ASR network path or run an inference.

Follow [models and cleanup](models-and-cleanup.md) to add a local or external cleanup model. Keep the first setup small: neither cleanup nor a second ASR engine is required.

## Recreate or recover

Keep the selected code revision, a private copy of the environment file, and any custom cleanup instructions. Cache directories can be downloaded again. On the new machine, install the same revision and dependencies, restore the environment with mode `0600` for the service account, adjust device selection and paths, then test health and a real transcription. Tokens saved in client credential stores must be entered again on a new device. Public examples do not reproduce a particular host's private GPU or network setup.
