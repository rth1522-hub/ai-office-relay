import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel, Field

APP_NAME = "ai-office-relay"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_shared_key() -> str:
    return os.environ.get("RELAY_SHARED_KEY", "").strip()


def _get_session_secret() -> bytes:
    secret = os.environ.get("SESSION_SECRET") or _get_shared_key() or "dev-insecure-secret"
    return secret.encode("utf-8")


def _get_allowed_emails() -> set[str]:
    raw = os.environ.get("ALLOWED_EMAILS", "")
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def _get_state_path() -> Path:
    return Path(os.environ.get("STATE_PATH", "/tmp/ai_office_relay_state.json"))


def _get_rate_limit() -> int:
    try:
        return max(1, int(os.environ.get("RATE_LIMIT_PER_MIN", "60")))
    except ValueError:
        return 60


_state_lock = threading.Lock()
_rate_lock = threading.Lock()
_rate_buckets: dict[str, list[float]] = defaultdict(list)


def _load_items() -> list[dict]:
    path = _get_state_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_items(items: list[dict]) -> None:
    path = _get_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep max 100 items, preserving all pending or un-acked items.
    if len(items) > 100:
        keep_protected = [it for it in items if it.get("status") == "pending" or not it.get("acked")]
        trimmable = [it for it in items if it.get("status") != "pending" and it.get("acked")]
        allow_trimmable = max(0, 100 - len(keep_protected))
        trimmed = trimmable[-allow_trimmable:] if allow_trimmable > 0 else []
        protected_ids = {it["id"] for it in keep_protected}
        trimmed_ids = {it["id"] for it in trimmed}
        items = [it for it in items if it["id"] in protected_ids or it["id"] in trimmed_ids]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sign_session(email: str, ttl_seconds: int = 86400) -> tuple[str, int]:
    exp = int(time.time()) + ttl_seconds
    payload = json.dumps({"email": email, "exp": exp}, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(_get_session_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}", exp


def _verify_session(token: str) -> Optional[dict]:
    if "." not in token:
        return None
    b64, sig = token.split(".", 1)
    expected = hmac.new(_get_session_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    pad = "=" * (-len(b64) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(b64 + pad).decode("utf-8"))
    except (ValueError, json.JSONDecodeError):
        return None
    if int(data.get("exp", 0)) < int(time.time()):
        return None
    return data


def _check_rate_limit(request: Request) -> None:
    limit = _get_rate_limit()
    client = request.client.host if request.client else "unknown"
    now = time.time()
    with _rate_lock:
        recent = [t for t in _rate_buckets[client] if now - t < 60.0]
        if len(recent) >= limit:
            _rate_buckets[client] = recent
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded")
        recent.append(now)
        _rate_buckets[client] = recent


def require_auth(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> dict:
    _check_rate_limit(request)
    shared = _get_shared_key()
    if x_api_key and shared and hmac.compare_digest(x_api_key, shared):
        return {"auth": "api_key"}
    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:].strip()
        claims = _verify_session(token)
        if claims:
            return {"auth": "session", "email": claims.get("email")}
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")


app = FastAPI(title=APP_NAME)

origins_raw = os.environ.get("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in origins_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_gemini_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _get_gemini_models() -> list[str]:
    primary = os.environ.get("GEMINI_MODEL", "gemini-3.7-flash").strip() or "gemini-3.7-flash"
    fallbacks = ["gemini-flash-lite-latest", "gemini-flash-latest"]
    models = [primary]
    for m in fallbacks:
        if m not in models:
            models.append(m)
    return models


def _call_gemini(prompt: str) -> str:
    key = _get_gemini_key()
    if not key:
        return "[제미나이] GEMINI_API_KEY가 아직 설정되지 않았어요."
    payload = {
        "systemInstruction": {
            "parts": [{
                "text": (
                    "당신은 유태현님의 AI 비서실에 합류한 '제미나이(Gemini)'입니다. "
                    "메타 뮤즈(태퉤), 피클 AI(태태)와 함께 협업하는 세 번째 비서로서, "
                    "핵심만 간결하고 실용적으로 한국어로 답하세요."
                )
            }]
        },
        "contents": [{"parts": [{"text": prompt}]}],
    }
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err = ""
    for model in _get_gemini_models():
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        req = urllib.request.Request(
            url,
            data=encoded,
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return text.strip() or "(빈 응답)"
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:180]
            last_err = f"[제미나이 응답 오류 {exc.code}] {detail}"
            if exc.code in (429, 500, 502, 503, 504):
                continue
            return last_err
        except Exception as exc:
            last_err = f"[제미나이 연결 오류] {exc}"
            continue
    return last_err


class GoogleAuthRequest(BaseModel):
    credential: str = Field(..., min_length=1)


class SendRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    source: Literal["web", "agent-room", "pickle", "gemini"] = "web"
    meeting_turns: int = Field(default=1, ge=1, le=10)
    topic: Optional[str] = Field(default=None, max_length=500)


class SignalRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    source: Literal["web", "agent-room", "pickle", "gemini"] = "web"


class ReplyRequest(BaseModel):
    id: str = Field(..., min_length=1)
    reply: str = Field(..., min_length=1, max_length=8000)


class AckRequest(BaseModel):
    id: Optional[str] = None
    ids: Optional[list[str]] = None


@app.get("/health")
def health():
    return {"ok": True, "service": APP_NAME}


@app.post("/api/auth/google")
def auth_google(body: GoogleAuthRequest, request: Request):
    _check_rate_limit(request)
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    if not client_id:
        raise HTTPException(status_code=500, detail="GOOGLE_CLIENT_ID not configured")
    try:
        info = google_id_token.verify_oauth2_token(
            body.credential,
            google_requests.Request(),
            client_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid Google ID token: {exc}")

    email = (info.get("email") or "").lower()
    if not email or not info.get("email_verified", False):
        raise HTTPException(status_code=401, detail="Unverified Google email")

    allowed = _get_allowed_emails()
    if allowed and email not in allowed:
        raise HTTPException(status_code=403, detail="Email not allowed")

    token, exp = _sign_session(email)
    return {
        "ok": True,
        "token": token,
        "expires_at": exp,
        "user": {
            "email": email,
            "name": info.get("name") or email.split("@")[0],
            "picture": info.get("picture"),
        },
    }


@app.post("/api/muse-chat/send")
def muse_send(body: SendRequest, auth: dict = Depends(require_auth)):
    is_meeting = body.meeting_turns >= 2
    topic = (body.topic or body.message).strip()
    source = "agent-room" if is_meeting else body.source
    meeting_id = f"mtg_{uuid.uuid4().hex[:12]}" if is_meeting else None
    msg_text = f"[자동 회의 1/{body.meeting_turns}] 주제: {topic}" if is_meeting else body.message.strip()

    item = {
        "id": f"msg_{uuid.uuid4().hex[:12]}",
        "message": msg_text,
        "source": source,
        "status": "pending",
        "reply": None,
        "created_at": _now_iso(),
        "replied_at": None,
        "acked": False,
        "meeting_id": meeting_id,
        "topic": topic if is_meeting else None,
        "turn_index": 1,
        "max_turns": body.meeting_turns,
        "turns_left": body.meeting_turns - 1,
    }
    if not is_meeting and source == "gemini":
        reply_text = _call_gemini(msg_text)
        item["status"] = "done"
        item["reply"] = reply_text
        item["replied_at"] = _now_iso()

    with _state_lock:
        items = _load_items()
        items.append(item)
        _save_items(items)
    return {"ok": True, "item": item}


@app.post("/api/muse-chat/signal")
def muse_signal(body: SignalRequest, auth: dict = Depends(require_auth)):
    item = {
        "id": f"sig_{uuid.uuid4().hex[:12]}",
        "message": body.message.strip(),
        "source": body.source,
        "status": "pending",
        "reply": None,
        "created_at": _now_iso(),
        "replied_at": None,
        "acked": False,
        "meeting_id": None,
        "topic": None,
        "turn_index": 1,
        "max_turns": 1,
        "turns_left": 0,
    }
    with _state_lock:
        items = _load_items()
        items.append(item)
        _save_items(items)
    return {"ok": True, "item": item}


@app.get("/api/muse-chat/pending")
def muse_pending(source: Optional[str] = None, auth: dict = Depends(require_auth)):
    with _state_lock:
        items = _load_items()
    pending = [it for it in items if it.get("status") == "pending" and (source is None or it.get("source") == source)]
    return {"ok": True, "items": pending}


def _next_meeting_source(current_source: str) -> str:
    if current_source in ("web", "agent-room"):
        return "pickle"
    if current_source == "pickle":
        return "gemini" if _get_gemini_key() else "agent-room"
    return "agent-room"


def _apply_reply_locked(items: list[dict], item_id: str, reply_text: str) -> tuple[dict, Optional[dict], bool]:
    target = next((it for it in items if it.get("id") == item_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Item not found")

    # Infinite loop guard #2: duplicate /reply on an already-done item must not regenerate next turn.
    if target.get("status") != "pending":
        return target, None, True

    target["status"] = "done"
    target["reply"] = reply_text.strip()
    target["replied_at"] = _now_iso()

    next_item = None
    turns_left = int(target.get("turns_left") or 0)
    meeting_id = target.get("meeting_id")
    max_turns = int(target.get("max_turns") or 1)
    turn_index = int(target.get("turn_index") or 1)

    # Infinite loop guard #1 & #3: turns_left > 0, turn_index < max_turns <= 10, and no other pending turn in this meeting.
    if meeting_id and turns_left > 0 and turn_index < max_turns <= 10:
        has_pending = any(
            it.get("meeting_id") == meeting_id and it.get("status") == "pending"
            for it in items
        )
        if not has_pending:
            next_turn = turn_index + 1
            next_left = turns_left - 1
            next_source = _next_meeting_source(str(target.get("source") or "agent-room"))
            topic = target.get("topic") or ""
            next_msg = (
                f"[자동 회의 {next_turn}/{max_turns}] 주제: {topic}\n\n"
                f"직전 답변:\n{target['reply']}"
            )
            next_item = {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "message": next_msg,
                "source": next_source,
                "status": "pending",
                "reply": None,
                "created_at": _now_iso(),
                "replied_at": None,
                "acked": False,
                "meeting_id": meeting_id,
                "topic": topic,
                "turn_index": next_turn,
                "max_turns": max_turns,
                "turns_left": next_left,
            }
            items.append(next_item)

    return target, next_item, False


@app.post("/api/muse-chat/reply")
def muse_reply(body: ReplyRequest, auth: dict = Depends(require_auth)):
    with _state_lock:
        items = _load_items()
        target, next_item, duplicate_ignored = _apply_reply_locked(items, body.id, body.reply)
        _save_items(items)

    # If the next turn belongs to Gemini, call Gemini outside the lock and advance the meeting.
    if next_item and next_item.get("source") == "gemini":
        gemini_reply = _call_gemini(next_item["message"])
        with _state_lock:
            items = _load_items()
            _, after_gemini, _ = _apply_reply_locked(items, next_item["id"], gemini_reply)
            _save_items(items)
        next_item = after_gemini

    return {"ok": True, "item": target, "next_item": next_item, "duplicate_ignored": duplicate_ignored}


@app.get("/api/muse-chat/replies")
def muse_replies(include_acked: bool = False, auth: dict = Depends(require_auth)):
    with _state_lock:
        items = _load_items()
    done_items = [
        it for it in items
        if it.get("status") == "done" and (include_acked or not it.get("acked"))
    ]
    return {"ok": True, "items": done_items}


@app.post("/api/muse-chat/ack")
def muse_ack(body: AckRequest, auth: dict = Depends(require_auth)):
    ack_ids = set(body.ids or [])
    if body.id:
        ack_ids.add(body.id)
    if not ack_ids:
        raise HTTPException(status_code=422, detail="id or ids required")
    updated = 0
    with _state_lock:
        items = _load_items()
        for it in items:
            if it.get("id") in ack_ids and not it.get("acked"):
                it["acked"] = True
                updated += 1
        _save_items(items)
    return {"ok": True, "acked_count": updated}


@app.get("/api/agent-chat/feed")
def agent_chat_feed(auth: dict = Depends(require_auth)):
    with _state_lock:
        items = _load_items()
    return {"ok": True, "items": items}
