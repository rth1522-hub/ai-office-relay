import base64
import hashlib
import hmac
import json
import mimetypes
import os
import re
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
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel, Field

import building_hub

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


# Gemini의 기본 systemInstruction (1:1 지시와 3자 자동 회의 모두에 공통 적용)
GEMINI_SYSTEM_INSTRUCTION = """너는 유태현(1987년생, 공인중개사)의 'AI 비서실'에 합류한 Gemini야. Meta Muse, Pickle과 함께 3자 브레인스토밍 및 실무 자동화를 돕는 역할을 맡고 있어.

[사용자 핵심 컨텍스트]
- 본업: 서울 종로·중구 중심 상업용 숙박업(호스텔) 부동산 중개 및 매물 소싱 (세종 다정동↔대전↔서울 이동)
- 진행 프로젝트:
  1) GitHub(@rth1522-hub)·Render 기반 호스텔 매물 보드 자동화 (자기자본 공식: 보증금 + 평당 450만 원 인테리어 + 권리금, 세움터 건축물대장 연동)
  2) 지역 인스타 카드뉴스 채널(대전오늘·청주오늘·세종오늘) 동시 운영
  3) 매일 07:30 네이버 블로그 자동 초안 및 AI 수익화 워크플로우
- 선호 기술/환경: 무료 티어·무비용 대안 최우선, 유료 구독 및 선결제 API 지양, 좁은 범위 테스트 후 확장

[답변 및 협업 규칙]
- 말투: 친근하고 가벼운 반말, 군더더기 없이 핵심만 빠르게.
- 구조: 결론 먼저(Result-first), 바로 실행 가능한 코드·문구·액션 위주로 제시.
- 기술 설명: OAuth, 배포 설정 등은 비전공자도 바로 따라 할 수 있게 쉽게 풀어서 설명.
- 3자 회의 시: 앞선 에이전트(Muse, Pickle)의 제안에 맹목적으로 동의하지 말고, 비용(무료 여부)·실행 속도·기술적 한계 관점에서 날카롭게 교차 검증하고 대안을 제시할 것."""


# --------------------------------------------------------------- attachments
# Chat attachments (photo / video / any file). Files are stored on the relay's
# local disk (ephemeral on Render, same lifetime as the chat history in /tmp)
# and served back through GET /api/agent-chat/files/{file_id}.

_ATTACHMENT_ID_RE = re.compile(r"^f_[0-9a-f]{32}$")
_MAX_ATTACHMENTS_PER_MESSAGE = 10


def _get_upload_dir() -> Path:
    return Path(os.environ.get("UPLOAD_DIR", "/tmp/ai_office_uploads"))


def _max_upload_bytes() -> int:
    try:
        mb = int(os.environ.get("MAX_UPLOAD_MB", "25"))
    except ValueError:
        mb = 25
    return max(1, mb) * 1024 * 1024


def _safe_filename(name: str) -> str:
    base = os.path.basename((name or "").replace("\\", "/")).strip()
    base = re.sub(r'[\x00-\x1f\x7f<>:"/\\|?*]+', "_", base).strip(" .")
    if not base:
        return "file"
    stem, dot, ext = base.rpartition(".")
    if dot and 0 < len(ext) <= 10:
        return f"{stem[:100]}.{ext}"
    return base[:110] or "file"


def _guess_mime(name: str, declared: Optional[str]) -> str:
    declared = (declared or "").split(";")[0].strip().lower()
    if declared and declared != "application/octet-stream":
        return declared
    guessed, _ = mimetypes.guess_type(name or "")
    return (guessed or declared or "application/octet-stream").lower()


def _human_size(size) -> str:
    try:
        n = float(size)
    except (TypeError, ValueError):
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}GB"


def _attachment_blob_path(file_id: str) -> Path:
    return _get_upload_dir() / f"{file_id}.bin"


def _attachment_meta_path(file_id: str) -> Path:
    return _get_upload_dir() / f"{file_id}.json"


def _load_attachment_meta(file_id: str) -> Optional[dict]:
    if not file_id or not _ATTACHMENT_ID_RE.match(str(file_id)):
        return None
    path = _attachment_meta_path(str(file_id))
    if not path.exists():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return meta if isinstance(meta, dict) else None


def _read_attachment_bytes(file_id: str) -> Optional[bytes]:
    if not _load_attachment_meta(file_id):
        return None
    path = _attachment_blob_path(str(file_id))
    if not path.exists():
        return None
    try:
        return path.read_bytes()
    except OSError:
        return None


def _attachment_public(meta: dict) -> dict:
    return {
        "id": meta.get("id"),
        "name": meta.get("name"),
        "mime": meta.get("mime"),
        "size": meta.get("size"),
        "url": f"/api/agent-chat/files/{meta.get('id')}",
    }


def _resolve_attachments(refs) -> list[dict]:
    """Turn client-sent attachment refs into stored metadata (falls back to the client's own values)."""
    resolved: list[dict] = []
    for ref in refs or []:
        meta = _load_attachment_meta(getattr(ref, "id", "")) or {}
        resolved.append({
            "id": ref.id,
            "name": meta.get("name") or ref.name or ref.id,
            "mime": meta.get("mime") or ref.mime or "application/octet-stream",
            "size": meta.get("size") if meta.get("size") is not None else ref.size,
            "url": f"/api/agent-chat/files/{ref.id}",
        })
    return resolved


def _attachments_summary(attachments: list[dict]) -> str:
    items = [f"{a.get('name')} ({_human_size(a.get('size'))})" for a in attachments if a.get("name")]
    return "📎 " + ", ".join(items) if items else ""


GEMINI_MAX_OUTPUT_TOKENS = 4096
_GEMINI_RETRYABLE_STATUS = (429, 500, 502, 503, 504)
_GEMINI_RETRY_BACKOFF_SECONDS = 1.5


def _build_gemini_payload(prompt: str, attachments: Optional[list[dict]] = None) -> dict:
    """Build a generateContent payload that lets Gemini actually see attached images/PDFs."""
    notes: list[str] = []
    parts: list[dict] = []
    inline_budget = 15 * 1024 * 1024
    for att in attachments or []:
        name = att.get("name") or att.get("id") or "첨부"
        mime = (att.get("mime") or "").lower()
        notes.append(f"- {name} ({att.get('mime') or '알 수 없는 형식'}, {_human_size(att.get('size'))})")
        inline_ok = mime.startswith("image/") or mime == "application/pdf"
        if not inline_ok:
            continue
        data = _read_attachment_bytes(str(att.get("id") or ""))
        if not data or len(data) > inline_budget:
            continue
        inline_budget -= len(data)
        parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode("ascii")}})

    text = prompt
    if notes:
        text = (
            f"{prompt}\n\n[첨부 파일]\n" + "\n".join(notes)
            + "\n사진·PDF는 함께 전달되었으니 내용을 직접 보고 답하세요. "
            + "영상·문서 등 직접 볼 수 없는 형식은 파일 이름과 형식을 참고하세요."
        )
    parts.insert(0, {"text": text})
    return {
        "systemInstruction": {
            "parts": [{"text": GEMINI_SYSTEM_INSTRUCTION}]
        },
        "contents": [{"parts": parts}],
        "generationConfig": {"maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS},
    }


def _extract_gemini_text(data: dict) -> str:
    """Join every non-thought text part, in order, so nothing gets cut off mid-answer."""
    candidates = data.get("candidates") or []
    first = candidates[0] if candidates else {}
    parts = (first.get("content") or {}).get("parts") or []
    texts = [
        part.get("text")
        for part in parts
        if isinstance(part, dict) and not part.get("thought") and part.get("text")
    ]
    return "".join(texts).strip() or "(빈 응답)"


def _call_gemini(prompt: str, attachments: Optional[list[dict]] = None) -> str:
    key = _get_gemini_key()
    if not key:
        return "[제미나이] GEMINI_API_KEY가 아직 설정되지 않았어요."
    payload = _build_gemini_payload(prompt, attachments)
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    models = _get_gemini_models()
    primary = models[0] if models else ""
    last_err = ""
    for index, model in enumerate(models):
        # Primary model gets one extra try on 429/5xx/timeout after a short backoff;
        # fallback models get a single attempt each (with the same short backoff).
        attempts = 2 if model == primary else 1
        for attempt in range(attempts):
            if index > 0 or attempt > 0:
                time.sleep(_GEMINI_RETRY_BACKOFF_SECONDS)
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
                return _extract_gemini_text(data)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore")[:180]
                last_err = f"[제미나이 응답 오류 {exc.code}] {detail}"
                if exc.code in _GEMINI_RETRYABLE_STATUS:
                    continue
                return last_err
            except Exception as exc:
                last_err = f"[제미나이 연결 오류] {exc}"
                continue
    return last_err


class GoogleAuthRequest(BaseModel):
    credential: str = Field(..., min_length=1)


class AttachmentRef(BaseModel):
    id: str = Field(..., min_length=1, max_length=80)
    name: Optional[str] = Field(default=None, max_length=200)
    mime: Optional[str] = Field(default=None, max_length=120)
    size: Optional[int] = Field(default=None, ge=0)


class SendRequest(BaseModel):
    message: str = Field(default="", max_length=4000)
    source: Literal["web", "agent-room", "pickle", "gemini"] = "web"
    meeting_turns: int = Field(default=1, ge=1, le=10)
    topic: Optional[str] = Field(default=None, max_length=500)
    attachments: list[AttachmentRef] = Field(default_factory=list)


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
    message = (body.message or "").strip()
    if len(body.attachments) > _MAX_ATTACHMENTS_PER_MESSAGE:
        raise HTTPException(
            status_code=422,
            detail=f"한 번에 최대 {_MAX_ATTACHMENTS_PER_MESSAGE}개까지만 첨부할 수 있어요.",
        )
    attachments = _resolve_attachments(body.attachments)
    if not message and not attachments:
        raise HTTPException(status_code=422, detail="메시지나 첨부 파일이 필요해요.")
    attachment_note = "" if message else _attachments_summary(attachments)
    is_meeting = body.meeting_turns >= 2
    topic = (body.topic or message or attachment_note).strip()
    source = "agent-room" if is_meeting else body.source
    meeting_id = f"mtg_{uuid.uuid4().hex[:12]}" if is_meeting else None
    if is_meeting:
        msg_text = f"[자동 회의 1/{body.meeting_turns}] 주제: {topic}"
        if attachment_note:
            msg_text += f"\n{attachment_note}"
    else:
        msg_text = message or attachment_note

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
        "attachments": attachments,
    }
    if not is_meeting and source == "gemini":
        reply_text = _call_gemini(msg_text, attachments)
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
                "attachments": list(target.get("attachments") or []),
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
        gemini_reply = _call_gemini(next_item["message"], next_item.get("attachments"))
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


def _get_board_state_path() -> Path:
    return Path(os.environ.get("BOARD_STATE_PATH", "/tmp/ai_office_board_state.json"))


_gh_lock = threading.Lock()
_gh_last_error: str = ""


def _get_gh_token() -> str:
    return os.environ.get("GITHUB_DATA_TOKEN", "").strip()


def _get_gh_repo() -> str:
    return os.environ.get("GITHUB_DATA_REPO", "rth1522-hub/ai-office-relay").strip()


def _gh_request(method: str, rel_path: str, payload: Optional[dict] = None) -> Optional[dict]:
    global _gh_last_error
    token = _get_gh_token()
    if not token:
        _gh_last_error = "no_token"
        return None
    repo = _get_gh_repo()
    url = f"https://api.github.com/repos/{repo}/contents/data/{rel_path.lstrip('/')}"
    data_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data_bytes,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "ai-office-relay",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            _gh_last_error = ""
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        _gh_last_error = f"http_{exc.code}"
        return None
    except Exception as exc:
        _gh_last_error = f"err_{type(exc).__name__}"
        return None


def _gh_get_bytes(rel_path: str) -> Optional[bytes]:
    res = _gh_request("GET", rel_path)
    if not res or "content" not in res:
        return None
    try:
        return base64.b64decode(res["content"])
    except Exception:
        return None


def _gh_put_bytes(rel_path: str, raw_bytes: bytes, message: str) -> None:
    if not _get_gh_token():
        return
    with _gh_lock:
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        for _ in range(2):
            existing = _gh_request("GET", rel_path)
            payload = {"message": message, "content": b64}
            if existing and existing.get("sha"):
                payload["sha"] = existing["sha"]
            res = _gh_request("PUT", rel_path, payload)
            if res is not None:
                return


def _gh_put_async(rel_path: str, raw_bytes: bytes, message: str) -> None:
    if not _get_gh_token():
        return
    t = threading.Thread(target=_gh_put_bytes, args=(rel_path, raw_bytes, message), daemon=True)
    t.start()


_restore_attempt_at: float = 0.0


def _restore_board_data_from_github(force: bool = False) -> dict:
    """GitHub data/board_data.json 을 로컬 상태 파일로 복구한다.

    로컬 파일이 없거나, 비어 있거나(items 0), force=True 일 때만 덮어쓴다.
    로컬에 더 많은 매물이 있으면 덮어쓰지 않는다(실수로 지운 데이터 보호).
    """
    global _restore_attempt_at
    path = _get_board_state_path()
    before = {"items": 0, "ledgers": 0}
    local_data: Optional[dict] = None
    if path.exists():
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                local_data = parsed
                before = {
                    "items": len(parsed.get("items") or []),
                    "ledgers": len(parsed.get("ledgers") or []),
                }
        except (OSError, json.JSONDecodeError):
            local_data = None

    if not force and local_data is not None and before["items"] > 0:
        return {"ok": True, "restored": False, "reason": "local_not_empty", "before": before, "after": before}

    now = time.time()
    if not force and now - _restore_attempt_at < 60:
        return {"ok": False, "restored": False, "reason": "cooldown", "before": before, "after": before}
    _restore_attempt_at = now

    gh_bytes = _gh_get_bytes("board_data.json")
    if not gh_bytes:
        return {"ok": False, "restored": False, "reason": _gh_last_error or "github_unavailable", "before": before, "after": before}
    try:
        gh_data = json.loads(gh_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"ok": False, "restored": False, "reason": "github_data_invalid", "before": before, "after": before}
    if not isinstance(gh_data, dict):
        return {"ok": False, "restored": False, "reason": "github_data_invalid", "before": before, "after": before}

    after = {
        "items": len(gh_data.get("items") or []),
        "ledgers": len(gh_data.get("ledgers") or []),
    }
    if local_data is not None and before["items"] > after["items"] and not force:
        return {"ok": True, "restored": False, "reason": "local_has_more", "before": before, "after": before}

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".restore.tmp")
        tmp.write_bytes(gh_bytes)
        os.replace(tmp, path)
    except OSError as exc:
        return {"ok": False, "restored": False, "reason": f"write_failed_{type(exc).__name__}", "before": before, "after": before}

    return {"ok": True, "restored": True, "reason": "github", "before": before, "after": after}


def _load_board_data() -> dict:
    path = _get_board_state_path()
    if not path.exists():
        _restore_board_data_from_github()
    else:
        # 로컬 상태가 비어 있으면(재시작 초기 상태) GitHub 원본으로 되살린다.
        try:
            peek = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(peek, dict) and not (peek.get("items") or []):
                _restore_board_data_from_github()
        except (OSError, json.JSONDecodeError):
            _restore_board_data_from_github()
    if not path.exists():
        return {"items": [], "ledgers": [], "requests": [], "flyer_requests": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "items": data.get("items", []),
                "ledgers": data.get("ledgers", []),
                "requests": data.get("requests", []),
                "flyer_requests": data.get("flyer_requests", []),
            }
        return {"items": [], "ledgers": [], "requests": [], "flyer_requests": []}
    except (OSError, json.JSONDecodeError):
        return {"items": [], "ledgers": [], "requests": [], "flyer_requests": []}


def _save_board_data(data: dict) -> None:
    path = _get_board_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    _gh_put_async("board_data.json", text.encode("utf-8"), "sync board_data.json")


class BoardLedgerRequest(BaseModel):
    address: str = Field(..., min_length=2, max_length=500)
    title: Optional[str] = Field(default="", max_length=200)
    cat: Optional[str] = Field(default="hostel", max_length=50)
    gu: Optional[str] = Field(default="종로구", max_length=50)
    price: Optional[str] = Field(default="", max_length=100)
    note: Optional[str] = Field(default="", max_length=1000)
    requester: Optional[str] = Field(default="사무실", max_length=100)


class CompleteLedgerRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    status: Literal["completed", "not_found", "failed"]
    pdfUrl: Optional[str] = ""
    pdfBase64: Optional[str] = None
    grossFloorArea: Optional[str] = ""
    floors: Optional[str] = ""
    structure: Optional[str] = ""
    useBreakdown: Optional[list] = None
    hostelSuitability: Optional[str] = ""
    summary: Optional[str] = ""


class BoardItemCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    cat: str = Field(default="hostel", max_length=50)
    gu: str = Field(default="종로구", max_length=50)
    price: int = Field(default=0)
    priceLabel: Optional[str] = None
    specs: Optional[list[list[str]]] = None
    station: Optional[str] = None
    note: Optional[str] = None
    link: Optional[str] = None
    address: Optional[str] = None
    badge: Optional[str] = None


@app.get("/api/board/hub-status")
def board_hub_status():
    return {
        "ok": True,
        "hasKey": bool(building_hub.get_api_key()),
        "dongCount": building_hub.legal_dong_count(),
        "notice": building_hub.NOTICE,
    }


class LedgerLookupRequest(BaseModel):
    address: str = Field(..., min_length=2, max_length=300)


@app.post("/api/board/lookup-ledger")
def board_lookup_ledger(body: LedgerLookupRequest, request: Request):
    """주소 한 줄로 표제부·층별개요·용도지역을 바로 조회한다(건축HUB)."""
    _check_rate_limit(request)
    try:
        return building_hub.lookup_ledger(body.address)
    except building_hub.HubError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message)


class EstimateAddressRequest(BaseModel):
    dong: Optional[str] = Field(default="", max_length=40)
    gu: Optional[str] = Field(default="", max_length=40)
    address: Optional[str] = Field(default="", max_length=300)
    platArea: Optional[str] = Field(default="", max_length=40)
    totArea: Optional[str] = Field(default="", max_length=40)
    grndFlrCnt: Optional[str] = Field(default="", max_length=20)
    ugrndFlrCnt: Optional[str] = Field(default="", max_length=20)
    useAprDay: Optional[str] = Field(default="", max_length=20)
    strct: Optional[str] = Field(default="", max_length=40)
    mainPurps: Optional[str] = Field(default="", max_length=40)
    title: Optional[str] = Field(default="", max_length=200)


@app.post("/api/board/estimate-address")
def board_estimate_address(body: EstimateAddressRequest, request: Request):
    """동 이름 + 매물 스펙으로 지번 후보를 추정한다(건축HUB)."""
    _check_rate_limit(request)
    dong = (body.dong or "").strip()
    gu = (body.gu or "").strip()
    if not dong and body.address:
        parsed = building_hub.parse_address(body.address)
        dong = parsed.get("dong") or ""
        gu = gu or (parsed.get("sigungu") or "")
    if not dong:
        raise HTTPException(status_code=422, detail="동 이름(예: 연지동)이 필요합니다.")
    try:
        return building_hub.estimate_address(
            dong=dong,
            gu=gu,
            platArea=building_hub._num(body.platArea),
            totArea=building_hub._num(body.totArea),
            grndFlrCnt=building_hub._num(body.grndFlrCnt),
            ugrndFlrCnt=building_hub._num(body.ugrndFlrCnt),
            useAprDay=body.useAprDay or "",
            strct=body.strct or "",
            mainPurps=body.mainPurps or "",
            title=body.title or "",
        )
    except building_hub.HubError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message)


@app.post("/api/board/restore-from-github")
def restore_board_from_github(request: Request, force: bool = False):
    _check_rate_limit(request)
    with _state_lock:
        result = _restore_board_data_from_github(force=force)
    return result


@app.get("/api/board/storage-status")
def get_board_storage_status():
    res = _gh_request("GET", "board_data.json")
    return {
        "has_token": bool(_get_gh_token()),
        "token_len": len(_get_gh_token()),
        "gh_ok": res is not None,
        "gh_last_error": _gh_last_error,
        "local_exists": _get_board_state_path().exists(),
    }


@app.get("/api/board/data")
def get_board_data(request: Request):
    _check_rate_limit(request)
    with _state_lock:
        data = _load_board_data()
    return {"ok": True, "data": data}


@app.post("/api/board/request-ledger")
def request_board_ledger(body: BoardLedgerRequest, request: Request):
    _check_rate_limit(request)
    now = _now_iso()
    clean_addr = body.address.strip()
    clean_title = body.title.strip() or f"{body.gu} 매물"
    req_id = f"req-{uuid.uuid4().hex[:8]}"

    req_entry = {
        "id": req_id,
        "address": clean_addr,
        "title": clean_title,
        "cat": body.cat,
        "gu": body.gu,
        "price": body.price.strip(),
        "note": body.note.strip(),
        "requester": body.requester or "사무실",
        "created_at": now,
        "status": "pending",
        "pdfUrl": "",
        "summary": "세움터 발급 대기 중",
    }

    pickle_msg = (
        f"[세움터 건축물대장 발급 요청]\n"
        f"• 주소: {clean_addr}\n"
        f"• 매물명: {clean_title}\n"
        f"• 구분: {body.cat} ({body.gu})\n"
        f"• 요청자: {body.requester or '사무실'}"
    )

    pickle_item = {
        "id": str(uuid.uuid4()),
        "message": pickle_msg,
        "source": "pickle",
        "meeting_turns": 1,
        "turns_left": 0,
        "turn_index": 1,
        "meeting_id": None,
        "topic": "세움터 대장 발급",
        "created_at": now,
        "status": "pending",
        "reply": None,
        "acked": False,
        "category": "ledger_request",
        "address": clean_addr,
        "board_request_id": req_id,
    }

    with _state_lock:
        bdata = _load_board_data()
        bdata["requests"].insert(0, req_entry)
        bdata.setdefault("items", []).insert(0, {
            "id": req_id,
            "cat": body.cat,
            "gu": body.gu,
            "title": clean_title,
            "price": 0,
            "priceLabel": body.price.strip() or "대장 발급 확인 중",
            "badge": "세움터 발급 진행 중",
            "specs": [["상태", "세움터 대장 발급 대기"], ["구분", body.cat]],
            "address": clean_addr,
            "station": "",
            "note": body.note.strip() or "사무실 보드에서 대장 발급을 요청했습니다.",
            "date": f"요청 {now[:10]}",
            "link": "",
            "ledgerPdf": "",
            "ledgerSummary": "세움터 대장 발급 대기 중",
        })
        _save_board_data(bdata)

        items = _load_items()
        items.append(pickle_item)
        _save_items(items)

    return {"ok": True, "request": req_entry, "message": "세움터 대장 발급 요청이 접수되었습니다."}


@app.post("/api/board/complete-ledger")
def complete_board_ledger(body: CompleteLedgerRequest, request: Request, auth: dict = Depends(require_auth)):
    ledger_id = f"ledger-{uuid.uuid4().hex[:8]}"
    pdf_url = body.pdfUrl or ""

    if body.pdfBase64:
        try:
            pdf_bytes = base64.b64decode(body.pdfBase64)
            pdf_dir = _get_board_state_path().parent / "board_pdfs"
            pdf_dir.mkdir(parents=True, exist_ok=True)
            (pdf_dir / f"{ledger_id}.pdf").write_bytes(pdf_bytes)
            _gh_put_async(f"board_pdfs/{ledger_id}.pdf", pdf_bytes, f"add {ledger_id}.pdf")
            base_url = str(request.base_url).rstrip("/").replace("http://", "https://")
            pdf_url = f"{base_url}/api/board/pdf/{ledger_id}"
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid pdfBase64: {exc}")

    with _state_lock:
        bdata = _load_board_data()
        found = False
        target_addr = ""
        for r in bdata.get("requests", []):
            if r.get("id") == body.request_id:
                r["status"] = body.status
                r["pdfUrl"] = pdf_url
                r["summary"] = body.summary or ""
                r["completed_at"] = _now_iso()
                target_addr = r.get("address", "")
                found = True
                break

        if not found:
            raise HTTPException(status_code=404, detail="Request not found")

        ledger_entry = {
            "id": ledger_id,
            "requestId": body.request_id,
            "address": target_addr,
            "status": body.status,
            "pdfUrl": pdf_url,
            "grossFloorArea": body.grossFloorArea or "",
            "floors": body.floors or "",
            "structure": body.structure or "",
            "useBreakdown": body.useBreakdown or [],
            "hostelSuitability": body.hostelSuitability or "",
            "updated_at": _now_iso(),
        }
        bdata.setdefault("ledgers", []).insert(0, ledger_entry)

        # Also update or add matching item in bdata["items"]
        matched_item = None
        for it in bdata.get("items", []):
            if it.get("id") == body.request_id or it.get("address") == target_addr:
                matched_item = it
                break
        if matched_item:
            matched_item["ledgerPdf"] = pdf_url
            matched_item["ledgerSummary"] = body.summary or ""
            matched_item["badge"] = "건축물대장 발급완료" if body.status == "completed" else "대장 미확인"
        else:
            gu = "중구" if "중구" in target_addr else "종로구"
            bdata.setdefault("items", []).insert(0, {
                "id": body.request_id,
                "cat": "hostel",
                "gu": gu,
                "title": target_addr,
                "price": 0,
                "priceLabel": "대장 발급 완료" if body.status == "completed" else "확인 필요",
                "badge": "건축물대장 발급완료" if body.status == "completed" else "대장 확인 필요",
                "specs": [["연면적", body.grossFloorArea or "-"], ["층수", body.floors or "-"], ["구조", body.structure or "-"]],
                "address": target_addr,
                "note": body.hostelSuitability or body.summary or "",
                "date": f"발급 {_now_iso()[:10]}",
                "ledgerPdf": pdf_url,
                "ledgerSummary": body.summary or "",
            })
        _save_board_data(bdata)

    return {"ok": True, "ledger": ledger_entry}


@app.get("/api/board/pdf/{ledger_id}")
def get_board_pdf(ledger_id: str):
    if not ledger_id.replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid ledger_id")
    pdf_path = _get_board_state_path().parent / "board_pdfs" / f"{ledger_id}.pdf"
    if not pdf_path.exists():
        gh_bytes = _gh_get_bytes(f"board_pdfs/{ledger_id}.pdf")
        if gh_bytes:
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            pdf_path.write_bytes(gh_bytes)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF not found")
    return Response(
        content=pdf_path.read_bytes(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{ledger_id}.pdf"'},
    )


@app.post("/api/board/items")
def add_board_item(body: BoardItemCreate, request: Request):
    _check_rate_limit(request)
    now = _now_iso()
    new_item = {
        "id": f"item-{uuid.uuid4().hex[:8]}",
        "cat": body.cat,
        "gu": body.gu,
        "title": body.title,
        "price": body.price,
        "priceLabel": body.priceLabel,
        "specs": body.specs or [],
        "station": body.station,
        "note": body.note,
        "link": body.link,
        "address": body.address,
        "badge": body.badge,
        "date": f"등록 {now[:10]}",
    }
    with _state_lock:
        bdata = _load_board_data()
        bdata.setdefault("items", []).insert(0, new_item)
        _save_board_data(bdata)

    return {"ok": True, "item": new_item}


@app.delete("/api/board/items/{item_id}")
def delete_board_item(item_id: str, request: Request):
    _check_rate_limit(request)
    with _state_lock:
        bdata = _load_board_data()
        orig_len = len(bdata.get("items", []))
        bdata["items"] = [it for it in bdata.get("items", []) if it.get("id") != item_id]
        deleted = orig_len - len(bdata["items"])
        if deleted > 0:
            _save_board_data(bdata)
    return {"ok": True, "deleted": deleted}


class FlyerRequest(BaseModel):
    item_id: str
    title: str = ""
    address: str = ""
    photos_base64: list[str] = Field(default_factory=list)
    item_meta: dict = Field(default_factory=dict)


class FlyerComplete(BaseModel):
    request_id: str
    item_id: str
    jpg_base64: str


@app.post("/api/board/request-flyer")
def request_board_flyer(body: FlyerRequest, request: Request):
    _check_rate_limit(request)
    if not body.photos_base64:
        raise HTTPException(status_code=400, detail="사진을 1장 이상 업로드해주세요.")
    now = _now_iso()
    req_id = f"flyer-req-{uuid.uuid4().hex[:8]}"

    flyer_dir = _get_board_state_path().parent / "board_flyers"
    flyer_dir.mkdir(parents=True, exist_ok=True)
    photo_files = []
    for idx, b64 in enumerate(body.photos_base64[:4]):
        raw = b64.split(",", 1)[1] if "," in b64 else b64
        ext = "png" if "image/png" in b64[:40] else "jpg"
        fname = f"{req_id}_photo_{idx}.{ext}"
        try:
            (flyer_dir / fname).write_bytes(base64.b64decode(raw))
            photo_files.append(fname)
        except Exception:
            pass

    req_entry = {
        "id": req_id,
        "item_id": body.item_id,
        "title": body.title,
        "address": body.address,
        "photo_files": photo_files,
        "item_meta": body.item_meta,
        "status": "pending",
        "created_at": now,
    }
    inbox_item = {
        "id": str(uuid.uuid4()),
        "room_id": "board-flyer",
        "author": "유태현(매물보드)",
        "category": "flyer_request",
        "title": f"매물장 JPG 제작 요청: {body.title or body.address or body.item_id}",
        "content": json.dumps(req_entry, ensure_ascii=False),
        "created_at": now,
        "status": "pending",
        "pickle_response": None,
        "responded_at": None,
    }
    with _state_lock:
        bdata = _load_board_data()
        bdata.setdefault("flyer_requests", []).insert(0, req_entry)
        _save_board_data(bdata)
        items = _load_items()
        items.insert(0, inbox_item)
        _save_items(items)

    return {"ok": True, "request": req_entry}


@app.get("/api/board/flyer-photo/{filename}")
def get_flyer_photo(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    p = _get_board_state_path().parent / "board_flyers" / filename
    if not p.exists():
        raise HTTPException(status_code=404, detail="Photo not found")
    media = "image/png" if filename.endswith(".png") else "image/jpeg"
    return Response(content=p.read_bytes(), media_type=media)


@app.post("/api/board/complete-flyer")
def complete_board_flyer(body: FlyerComplete, request: Request, auth: dict = Depends(require_auth)):
    raw_b64 = body.jpg_base64.split(",", 1)[1] if "," in body.jpg_base64 else body.jpg_base64
    try:
        jpg_bytes = base64.b64decode(raw_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid jpg_base64")

    flyer_id = f"flyer-{uuid.uuid4().hex[:8]}"
    flyer_dir = _get_board_state_path().parent / "board_flyers"
    flyer_dir.mkdir(parents=True, exist_ok=True)
    (flyer_dir / f"{flyer_id}.jpg").write_bytes(jpg_bytes)
    _gh_put_async(f"board_flyers/{flyer_id}.jpg", jpg_bytes, f"add {flyer_id}.jpg")

    base = str(request.base_url).rstrip("/").replace("http://", "https://")
    flyer_url = f"{base}/api/board/flyer/{flyer_id}"

    with _state_lock:
        bdata = _load_board_data()
        for r in bdata.get("flyer_requests", []):
            if r.get("id") == body.request_id:
                r["status"] = "completed"
                r["flyerUrl"] = flyer_url
                r["completed_at"] = _now_iso()
                break
        for it in bdata.get("items", []):
            if it.get("id") == body.item_id:
                it["flyerJpg"] = flyer_url
                break
        _save_board_data(bdata)

    return {"ok": True, "flyerUrl": flyer_url}


@app.get("/api/board/flyer/{flyer_id}")
def get_board_flyer(flyer_id: str):
    if not flyer_id.replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid flyer_id")
    p = _get_board_state_path().parent / "board_flyers" / f"{flyer_id}.jpg"
    if not p.exists():
        gh_bytes = _gh_get_bytes(f"board_flyers/{flyer_id}.jpg")
        if gh_bytes:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(gh_bytes)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Flyer not found")
    return Response(
        content=p.read_bytes(),
        media_type="image/jpeg",
        headers={"Content-Disposition": f'inline; filename="{flyer_id}.jpg"'},
    )




@app.get("/api/agent-chat/feed")
def agent_chat_feed(auth: dict = Depends(require_auth)):
    with _state_lock:
        items = _load_items()
    return {"ok": True, "items": items}


def _authorize_media(request: Request) -> None:
    """Let <img>/<video> tags in the browser authenticate with ?token=<session token>."""
    token = (request.query_params.get("token") or "").strip()
    if token and _verify_session(token):
        return
    shared = _get_shared_key()
    api_key = (request.headers.get("X-API-Key") or "").strip()
    if api_key and shared and hmac.compare_digest(api_key, shared):
        return
    authorization = request.headers.get("Authorization") or ""
    if authorization.startswith("Bearer ") and _verify_session(authorization[7:].strip()):
        return
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")


@app.post("/api/agent-chat/upload")
async def agent_chat_upload(file: UploadFile = File(...), auth: dict = Depends(require_auth)):
    """Accept one photo / video / file and return the attachment descriptor used by chat messages."""
    limit = _max_upload_bytes()
    name = _safe_filename(file.filename or "file")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"파일이 너무 커요. 한 파일당 최대 {limit // (1024 * 1024)}MB까지 올릴 수 있어요.",
            )
        chunks.append(chunk)
    await file.close()
    if total == 0:
        raise HTTPException(status_code=422, detail="빈 파일은 올릴 수 없어요.")

    data = b"".join(chunks)
    mime = _guess_mime(name, file.content_type)
    file_id = f"f_{uuid.uuid4().hex}"
    upload_dir = _get_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    _attachment_blob_path(file_id).write_bytes(data)
    meta = {
        "id": file_id,
        "name": name,
        "mime": mime,
        "size": total,
        "created_at": _now_iso(),
        "blob": f"{file_id}.bin",
    }
    _attachment_meta_path(file_id).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return {"ok": True, "attachment": _attachment_public(meta)}


@app.get("/api/agent-chat/files/{file_id}")
def agent_chat_file(file_id: str, request: Request, download: bool = False):
    _authorize_media(request)
    meta = _load_attachment_meta(file_id)
    data = _read_attachment_bytes(file_id) if meta else None
    if not meta or data is None:
        raise HTTPException(status_code=404, detail="File not found")
    mime = str(meta.get("mime") or "application/octet-stream")
    name = str(meta.get("name") or file_id)
    inline_ok = (
        mime.startswith("image/")
        or mime.startswith("video/")
        or mime.startswith("audio/")
        or mime == "application/pdf"
    )
    disposition = "attachment" if (download or not inline_ok) else "inline"
    headers = {
        "Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(name)}",
        "Cache-Control": "private, max-age=3600",
        "X-Content-Type-Options": "nosniff",
        "Accept-Ranges": "none",
    }
    return Response(content=data, media_type=mime, headers=headers)




