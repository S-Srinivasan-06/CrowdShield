"""Optional outbound alert webhook.

The target URL comes ONLY from the environment variable ``CROWDSHIELD_ALERT_WEBHOOK`` (never from
the UI or API, so a remote user cannot point the server at an arbitrary host). Delivery happens
on a background worker thread fed by a bounded queue, so the inference loop never blocks on the
network. The outcome of each delivery is written to ``event["delivery"]``.

``delivery`` values:
    {"status": "disabled"}                      no webhook configured
    {"status": "pending"}                       queued, not sent yet
    {"status": "ok", "http_status": 200}        receiver answered 2xx
    {"status": "error", "http_status": 500}     receiver answered non-2xx
    {"status": "error", "error": "..."}         network error / timeout
    {"status": "dropped", "error": "queue full"}
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from typing import Optional
from urllib.parse import urlparse

ENV_WEBHOOK = "CROWDSHIELD_ALERT_WEBHOOK"
TIMEOUT_SEC = 5.0
QUEUE_SIZE = 100


def validate_webhook_url(url: str) -> str:
    """Return the url if it is a well-formed http(s) URL, else raise ValueError."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"{ENV_WEBHOOK} must be an http:// or https:// URL, got {url!r}")
    return url.strip()


class AlertDispatcher:
    def __init__(self, url: Optional[str] = None, timeout: float = TIMEOUT_SEC):
        """``url=None`` reads the env var. An invalid value disables the webhook (logged)."""
        raw = os.environ.get(ENV_WEBHOOK, "") if url is None else url
        self.url: Optional[str] = None
        self.config_error: Optional[str] = None
        self.timeout = timeout
        if raw and raw.strip():
            try:
                self.url = validate_webhook_url(raw)
            except ValueError as e:
                self.config_error = str(e)
                print(f"[Alerts] Webhook disabled: {e}")
        self._queue: queue.Queue = queue.Queue(maxsize=QUEUE_SIZE)
        self._thread: Optional[threading.Thread] = None
        self._thread_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.url is not None

    def submit(self, event: dict, run_id: Optional[str] = None) -> None:
        """Queue an alert event for delivery. Never blocks; records the result on ``event``."""
        if not self.enabled:
            event["delivery"] = {"status": "disabled"}
            return
        event["delivery"] = {"status": "pending"}
        payload = {
            "run_id": run_id,
            "stage": event.get("stage"),
            "score": event.get("score"),
            "ts": event.get("ts", time.time()),
            "count": event.get("count"),
        }
        try:
            self._queue.put_nowait((event, payload))
        except queue.Full:
            event["delivery"] = {"status": "dropped", "error": "queue full"}
            return
        self._ensure_worker()

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait until queued alerts have been processed. Returns True if the queue drained."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.02)
        return self._queue.unfinished_tasks == 0

    def _ensure_worker(self) -> None:
        with self._thread_lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._worker, name="alert-webhook", daemon=True
                )
                self._thread.start()

    def _worker(self) -> None:
        while True:
            event, payload = self._queue.get()
            try:
                event["delivery"] = self._post(payload)
            except Exception as e:  # never let the worker die
                event["delivery"] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
            finally:
                self._queue.task_done()

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "crowdshield-alerts"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                code = resp.status
            return {"status": "ok" if 200 <= code < 300 else "error", "http_status": code}
        except urllib.error.HTTPError as e:
            return {"status": "error", "http_status": e.code}
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}
