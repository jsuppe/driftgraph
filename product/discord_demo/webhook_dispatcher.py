"""
Phase 13.5b — outbound webhook dispatcher.

When state changes in a project's Driftgraph that Loom should know
about (foundation drift detected, a claim got superseded by a new
write, a Loom-triggered retraction landed), the bot fires an event
to a per-project webhook URL configured in `projects.yaml` as
`loom_drift_webhook`. Loom's local cache becomes a near-real-time
mirror; PreToolUse hooks read from cache with no per-edit
Driftgraph round-trip.

Why a separate module:
  * The bot's `_process_message` and the warrants endpoint's
    retraction handler both fire events; they share the dispatcher.
  * Aiohttp `ClientSession` is a real resource — we want to
    instantiate a small number, not one per event.
  * The HMAC + payload shape can be revised here without touching
    the call sites.

Design choices:
  * **Fire-and-forget.** Webhook POSTs run on the asyncio event
    loop but the bot doesn't await them — a slow / down Loom side
    must not block the bot's normal flow. Failures get logged.
  * **Same shared secret as inbound.** `LOOM_WEBHOOK_SECRET`
    signs both directions. Loom's webhook server verifies with
    `X-Hub-Signature-256` exactly as Driftgraph does for inbound.
  * **Per-project URLs.** Each project in `projects.yaml` can have
    its own `loom_drift_webhook` URL; events for that project's
    graph go to that URL. Empty / missing = events not fired.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from typing import Any, Optional

import aiohttp


log = logging.getLogger("driftgraph.webhook")


EVENT_FOUNDATION_DRIFT = "foundation_drift_detected"
EVENT_CLAIM_SUPERSEDED = "claim_superseded"
EVENT_CLAIM_INVALIDATED = "claim_invalidated"
EVENT_WARRANT_INGESTED = "warrant_ingested"


class WebhookDispatcher:
    """One per project. Holds the URL, secret, and a shared
    aiohttp.ClientSession. Use `await dispatcher.fire(event, payload)`
    to send."""

    def __init__(
        self,
        project_name: str,
        url: str,
        secret: str,
        timeout_s: int = 10,
    ):
        self.project_name = project_name
        self.url = url
        self.secret = secret
        self.timeout_s = timeout_s
        # Lazily-built session. The bot's event loop owns it; we
        # don't create the session until the first fire so it
        # binds to the right loop.
        self._session: Optional[aiohttp.ClientSession] = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout_s),
            )
        return self._session

    async def fire(self, event_type: str, payload: dict[str, Any]) -> bool:
        """Fire one event. Returns True on 2xx, False otherwise.
        The caller usually doesn't care about the return — failures
        are logged."""
        body_dict = {
            "event": event_type,
            "project": self.project_name,
            "fired_at": int(time.time() * 1000),
            **payload,
        }
        body = json.dumps(body_dict).encode("utf-8")
        sig = "sha256=" + hmac.new(
            self.secret.encode("utf-8"), body, hashlib.sha256,
        ).hexdigest()
        try:
            session = await self._ensure_session()
            async with session.post(
                self.url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Hub-Signature-256": sig,
                    "User-Agent": "driftgraph-webhook/1",
                },
            ) as resp:
                if 200 <= resp.status < 300:
                    log.info(
                        f"webhook fired event={event_type} "
                        f"project={self.project_name} "
                        f"→ {self.url} ({resp.status})"
                    )
                    return True
                else:
                    text = await resp.text()
                    log.warning(
                        f"webhook fire returned {resp.status} for "
                        f"event={event_type} project={self.project_name}: "
                        f"{text[:200]}"
                    )
                    return False
        except asyncio.TimeoutError:
            log.warning(
                f"webhook fire timed out for event={event_type} "
                f"project={self.project_name} (timeout {self.timeout_s}s)"
            )
            return False
        except Exception:
            log.exception(
                f"webhook fire crashed for event={event_type} "
                f"project={self.project_name}"
            )
            return False

    def fire_and_forget(
        self, event_type: str, payload: dict[str, Any]
    ) -> None:
        """Schedule the fire on the event loop without awaiting.
        Use this from the bot's hot path — we don't want the
        Discord-message processing to block on a slow Loom side."""
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.fire(event_type, payload))
        except RuntimeError:
            # No running loop — extremely unlikely in the bot
            # context; treat as a config error.
            log.error(
                "fire_and_forget called outside an event loop "
                f"(event={event_type} project={self.project_name})"
            )

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()


class WebhookRegistry:
    """Per-project dispatcher map, populated at bot startup from
    projects.yaml. Look up via `registry.get(project_name)`; returns
    None when the project doesn't have a webhook configured (which
    is the common case — webhooks are opt-in)."""

    def __init__(self):
        self._dispatchers: dict[str, WebhookDispatcher] = {}

    def register(
        self, project_name: str, url: str, secret: str,
    ) -> None:
        if not url or not secret:
            return
        self._dispatchers[project_name] = WebhookDispatcher(
            project_name=project_name,
            url=url,
            secret=secret,
        )
        log.info(
            f"webhook registered for project={project_name} "
            f"→ {url}"
        )

    def get(self, project_name: str) -> Optional[WebhookDispatcher]:
        return self._dispatchers.get(project_name)

    def fire_and_forget(
        self,
        project_name: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        """Convenience: lookup + fire-and-forget. No-op when the
        project has no webhook. Use this from bot call sites that
        don't want to know whether the project opted in."""
        d = self._dispatchers.get(project_name)
        if d is not None:
            d.fire_and_forget(event_type, payload)

    async def close_all(self) -> None:
        for d in self._dispatchers.values():
            try:
                await d.close()
            except Exception:
                log.exception(
                    f"webhook close failed for "
                    f"project={d.project_name}"
                )
