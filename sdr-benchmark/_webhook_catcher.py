"""Tiny aiohttp catcher for testing Phase 13.5b push webhooks.
Logs every POST it receives and returns 200. Run in the background:
  python _webhook_catcher.py
Listens on 127.0.0.1:9001/drift-events"""
import asyncio
import hashlib
import hmac
import json
import logging
import pathlib

from aiohttp import web

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [catcher] %(message)s")
log = logging.getLogger("catcher")

SECRET = pathlib.Path.home().joinpath(
    ".driftgraph", "loom-webhook-secret"
).read_text(encoding="utf-8").strip()


async def handle(request):
    body = await request.read()
    sig = request.headers.get("X-Hub-Signature-256", "")
    expected = "sha256=" + hmac.new(
        SECRET.encode(), body, hashlib.sha256
    ).hexdigest()
    sig_ok = hmac.compare_digest(expected, sig)
    try:
        payload = json.loads(body.decode())
    except Exception:
        payload = {"_raw": body.decode("utf-8", errors="replace")}
    log.info(
        f"received event={payload.get('event','?')} "
        f"project={payload.get('project','?')} "
        f"sig_ok={sig_ok} "
        f"keys={list(payload.keys())}"
    )
    log.info(f"  payload: {json.dumps(payload, indent=2)[:500]}")
    return web.json_response({"ok": True}, status=200)


app = web.Application()
app.router.add_post("/drift-events", handle)
log.info("catcher listening on http://127.0.0.1:9001/drift-events")
web.run_app(app, host="127.0.0.1", port=9001, print=None)
