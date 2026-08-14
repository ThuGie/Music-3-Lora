"""Optional Discord/Slack-compatible webhook notifications."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any


def send_webhook(url: str, content: str, embeds: list[dict[str, Any]] | None = None) -> bool:
    url = (url or '').strip()
    if not url:
        return False
    payload: dict[str, Any] = {'content': content[:1900]}
    if embeds:
        payload['embeds'] = embeds[:10]
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json', 'User-Agent': 'MiniMax-Music3-LoRA'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:  # noqa: S310
            return 200 <= getattr(resp, 'status', 200) < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def notify_async(url: str, content: str, embeds: list[dict[str, Any]] | None = None) -> None:
    if not (url or '').strip():
        return

    def _run():
        send_webhook(url, content, embeds)

    threading.Thread(target=_run, daemon=True).start()
