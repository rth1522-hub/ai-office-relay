#!/usr/bin/env python3
"""Meta Muse helper for ai-office-relay. Reads RELAY_SHARED_KEY from env only."""

import argparse
import json
import os
import sys
import urllib.request


def _headers():
    key = os.environ.get("RELAY_SHARED_KEY", "").strip()
    if not key:
        raise RuntimeError("RELAY_SHARED_KEY environment variable is required")
    return {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-API-Key": key,
    }


def _req(base_url: str, path: str, method: str = "GET", payload: dict | None = None):
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=_headers(), method=method)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    p = argparse.ArgumentParser(description="Muse helper for ai-office-relay")
    p.add_argument("--url", default=os.environ.get("RELAY_URL", "http://127.0.0.1:8000"))
    sub = p.add_subparsers(dest="cmd", required=True)

    s_sig = sub.add_parser("signal")
    s_sig.add_argument("message")
    s_sig.add_argument("--source", default="agent-room")

    s_pen = sub.add_parser("pending")
    s_pen.add_argument("--source", default="agent-room")

    s_rep = sub.add_parser("reply")
    s_rep.add_argument("id")
    s_rep.add_argument("reply")

    sub.add_parser("feed")

    args = p.parse_args()
    if args.cmd == "signal":
        out = _req(args.url, "/api/muse-chat/signal", "POST", {"message": args.message, "source": args.source})
    elif args.cmd == "pending":
        out = _req(args.url, f"/api/muse-chat/pending?source={args.source}")
    elif args.cmd == "reply":
        out = _req(args.url, "/api/muse-chat/reply", "POST", {"id": args.id, "reply": args.reply})
    else:
        out = _req(args.url, "/api/agent-chat/feed")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
