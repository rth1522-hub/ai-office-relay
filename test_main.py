import base64
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import main as relay


@pytest.fixture(autouse=True)
def clean_env(tmp_path, monkeypatch):
    state_file = tmp_path / "state.json"
    monkeypatch.setenv("RELAY_SHARED_KEY", "test-shared-key-at-least-32-chars-long-12345")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("ALLOWED_EMAILS", "rth1522@gmail.com")
    monkeypatch.setenv("STATE_PATH", str(state_file))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "200")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    relay._rate_buckets.clear()
    yield


client = TestClient(relay.app)
API_HEADERS = {"X-API-Key": "test-shared-key-at-least-32-chars-long-12345"}


def test_google_login_and_session_token():
    with patch("main.google_id_token.verify_oauth2_token") as mock_verify:
        mock_verify.return_value = {
            "email": "rth1522@gmail.com",
            "email_verified": True,
            "name": "태현",
        }
        res = client.post("/api/auth/google", json={"credential": "fake-id-token"})
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    token = data["token"]

    # Session token works for protected routes
    feed = client.get("/api/agent-chat/feed", headers={"Authorization": f"Bearer {token}"})
    assert feed.status_code == 200


def test_auth_key_rejected_when_missing_or_wrong():
    assert client.get("/api/muse-chat/pending").status_code == 401
    assert client.get("/api/muse-chat/pending", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/agent-chat/feed", headers={"Authorization": "Bearer bad.token"}).status_code == 401


def test_out_of_range_meeting_turns_422():
    res0 = client.post("/api/muse-chat/send", json={"message": "주제", "meeting_turns": 0}, headers=API_HEADERS)
    res11 = client.post("/api/muse-chat/send", json={"message": "주제", "meeting_turns": 11}, headers=API_HEADERS)
    assert res0.status_code == 422
    assert res11.status_code == 422


def test_auto_meeting_4_turns_and_duplicate_reply_guard():
    # Turn 1: created as agent-room (for Muse)
    r1 = client.post("/api/muse-chat/send", json={"message": "신규 수익 아이디어", "meeting_turns": 4}, headers=API_HEADERS)
    assert r1.status_code == 200
    item1 = r1.json()["item"]
    assert item1["source"] == "agent-room"
    assert item1["turn_index"] == 1
    assert item1["turns_left"] == 3
    assert "[자동 회의 1/4] 주제: 신규 수익 아이디어" in item1["message"]

    # Reply 1 -> queues Turn 2 for pickle
    rep1 = client.post("/api/muse-chat/reply", json={"id": item1["id"], "reply": "뮤즈 1안입니다."}, headers=API_HEADERS)
    assert rep1.status_code == 200
    item2 = rep1.json()["next_item"]
    assert item2["source"] == "pickle"
    assert item2["turn_index"] == 2
    assert item2["turns_left"] == 2
    assert "뮤즈 1안입니다." in item2["message"]

    # Duplicate reply on item1 must NOT regenerate Turn 2
    dup = client.post("/api/muse-chat/reply", json={"id": item1["id"], "reply": "중복 답변"}, headers=API_HEADERS)
    assert dup.status_code == 200
    assert dup.json()["duplicate_ignored"] is True
    assert dup.json()["next_item"] is None

    # Reply 2 -> queues Turn 3 for agent-room
    rep2 = client.post("/api/muse-chat/reply", json={"id": item2["id"], "reply": "피클 2안입니다."}, headers=API_HEADERS)
    item3 = rep2.json()["next_item"]
    assert item3["source"] == "agent-room"
    assert item3["turn_index"] == 3
    assert item3["turns_left"] == 1

    # Reply 3 -> queues Turn 4 for pickle
    rep3 = client.post("/api/muse-chat/reply", json={"id": item3["id"], "reply": "뮤즈 3안입니다."}, headers=API_HEADERS)
    item4 = rep3.json()["next_item"]
    assert item4["source"] == "pickle"
    assert item4["turn_index"] == 4
    assert item4["turns_left"] == 0

    # Reply 4 -> turns_left == 0, meeting ends (no Turn 5)
    rep4 = client.post("/api/muse-chat/reply", json={"id": item4["id"], "reply": "피클 최종 정리입니다."}, headers=API_HEADERS)
    assert rep4.status_code == 200
    assert rep4.json()["next_item"] is None

    # Feed has all 4 turns
    feed = client.get("/api/agent-chat/feed", headers=API_HEADERS).json()["items"]
    assert len(feed) == 4
    assert all(it["status"] == "done" for it in feed)


def test_gemini_direct_and_3way_meeting(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    with patch("main._call_gemini", return_value="제미나이 즉시 응답입니다."):
        res = client.post(
            "/api/muse-chat/send",
            json={"message": "오늘 요약", "source": "gemini", "meeting_turns": 1},
            headers=API_HEADERS,
        )
    assert res.status_code == 200
    item = res.json()["item"]
    assert item["status"] == "done"
    assert item["reply"] == "제미나이 즉시 응답입니다."

    # 3-turn meeting: Muse -> Pickle -> Gemini (auto)
    r1 = client.post("/api/muse-chat/send", json={"message": "3자 회의", "meeting_turns": 3}, headers=API_HEADERS)
    m1 = r1.json()["item"]
    assert m1["source"] == "agent-room"

    r2 = client.post("/api/muse-chat/reply", json={"id": m1["id"], "reply": "뮤즈 1턴"}, headers=API_HEADERS)
    m2 = r2.json()["next_item"]
    assert m2["source"] == "pickle"

    with patch("main._call_gemini", return_value="제미나이 3턴 마무리"):
        r3 = client.post("/api/muse-chat/reply", json={"id": m2["id"], "reply": "피클 2턴"}, headers=API_HEADERS)
    assert r3.status_code == 200
    assert r3.json()["next_item"] is None

    feed = client.get("/api/agent-chat/feed", headers=API_HEADERS).json()["items"]
    meeting_items = [it for it in feed if it.get("meeting_id") == m1["meeting_id"]]
    assert [it["source"] for it in meeting_items] == ["agent-room", "pickle", "gemini"]
    assert all(it["status"] == "done" for it in meeting_items)


def test_board_data_and_ledger_request():
    # 1. Get initial board data
    res = client.get("/api/board/data")
    assert res.status_code == 200
    data = res.json()["data"]
    assert "items" in data
    assert "ledgers" in data
    assert "requests" in data

    # 2. Request ledger
    req_body = {
        "address": "종로구 관철동 12-7",
        "title": "관철동 상가",
        "cat": "hostel",
        "gu": "종로구",
        "price": "보증금 1억 / 월세 750만",
        "note": "테스트 요청",
        "requester": "유태현",
    }
    r = client.post("/api/board/request-ledger", json=req_body)
    assert r.status_code == 200
    req_id = r.json()["request"]["id"]

    # 3. Check pending items for pickle
    pend = client.get("/api/muse-chat/pending?source=pickle", headers=API_HEADERS).json()["items"]
    ledger_pends = [p for p in pend if p.get("category") == "ledger_request"]
    assert len(ledger_pends) == 1
    assert ledger_pends[0]["address"] == "종로구 관철동 12-7"

    # 4. Complete ledger
    comp_body = {
        "request_id": req_id,
        "status": "completed",
        "pdfUrl": "ledger-docs/종로구_관철동_12-7_일반건축물대장.pdf",
        "grossFloorArea": "281.51㎡",
        "summary": "발급 완료",
    }
    comp = client.post("/api/board/complete-ledger", json=comp_body, headers=API_HEADERS)
    assert comp.status_code == 200
    assert comp.json()["ledger"]["status"] == "completed"

    # 5. Check board data has updated request & ledger
    updated = client.get("/api/board/data").json()["data"]
    assert any(x["id"] == req_id and x["status"] == "completed" for x in updated["requests"])
    assert any(x["address"] == "종로구 관철동 12-7" for x in updated["ledgers"])




def test_legal_dong_parsing_offline():
    import building_hub as hub

    assert hub.legal_dong_count() > 15000

    r = hub.parse_address("서울특별시 종로구 연지동 62-2")
    assert r["resolved"] is True
    assert (r["sigunguCd"], r["bjdongCd"]) == ("11110", "16000")
    assert (r["bun"], r["ji"]) == ("0062", "0002")

    r = hub.parse_address("충북 청주시 청원구 오창읍 양청리 825")
    assert r["resolved"] is True
    assert r["bjdongCd"] == "25345"
    assert "오창읍" in r["fullJibun"]

    r = hub.parse_address("서울 종로구 창경궁로16길 14-6")
    assert r["resolved"] is False
    assert r["roadAddress"] is True
    assert r["road"] == "창경궁로16길"


def test_board_hub_status():
    res = client.get("/api/board/hub-status")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["dongCount"] > 15000


def test_lookup_ledger_requires_key(monkeypatch):
    monkeypatch.delenv("DATA_GO_KR_API_KEY", raising=False)
    res = client.post("/api/board/lookup-ledger", json={"address": "서울특별시 종로구 연지동 62-2"})
    assert res.status_code == 503
    assert "DATA_GO_KR_API_KEY" in res.json()["detail"]


def test_lookup_ledger_ok(monkeypatch):
    import building_hub as hub

    payload = {"ok": True, "resolved": True, "found": True,
               "address": {"fullJibun": "서울특별시 종로구 연지동 62-2"},
               "title": {"totArea": 914.77}, "floors": [], "zones": [], "notice": hub.NOTICE}
    monkeypatch.setattr(hub, "lookup_ledger", lambda address: payload)
    res = client.post("/api/board/lookup-ledger", json={"address": "연지동 62-2"})
    assert res.status_code == 200
    assert res.json()["found"] is True


def test_estimate_address_requires_dong():
    res = client.post("/api/board/estimate-address", json={"platArea": "300"})
    assert res.status_code == 422


def test_estimate_address_ok(monkeypatch):
    import building_hub as hub

    captured = {}

    def fake_estimate(dong, gu="", **want):
        captured.update({"dong": dong, "gu": gu, "want": want})
        return {"ok": True, "confirmed": True, "candidates": [], "best": {"address": "서울특별시 종로구 연지동 62-2"}}

    monkeypatch.setattr(hub, "estimate_address", fake_estimate)
    res = client.post("/api/board/estimate-address", json={
        "dong": "연지동", "gu": "종로구", "platArea": "324.52",
        "totArea": "914.77", "grndFlrCnt": "5층", "useAprDay": "1990.12.19",
    })
    assert res.status_code == 200
    body = res.json()
    assert body["confirmed"] is True
    assert captured["dong"] == "연지동"
    assert captured["want"]["platArea"] == 324.52
    assert captured["want"]["grndFlrCnt"] == 5.0


def test_board_restore_from_github(monkeypatch, tmp_path):
    state = tmp_path / "board_state.json"
    monkeypatch.setenv("BOARD_STATE_PATH", str(state))
    state.write_text('{"items": [], "ledgers": []}', encoding="utf-8")
    gh_payload = {"items": [{"id": "a"}, {"id": "b"}], "ledgers": [{"id": "l1"}]}
    monkeypatch.setattr(relay, "_gh_get_bytes", lambda p: __import__("json").dumps(gh_payload).encode())
    monkeypatch.setattr(relay, "_restore_attempt_at", 0.0)
    res = client.post("/api/board/restore-from-github")
    assert res.status_code == 200
    body = res.json()
    assert body["restored"] is True
    assert body["after"] == {"items": 2, "ledgers": 1}
    saved = __import__("json").loads(state.read_text(encoding="utf-8"))
    assert len(saved["items"]) == 2


def _upload(name="사진 테스트.png", data=b"\x89PNG\r\n\x1a\n" + b"0" * 64, mime="image/png"):
    res = client.post("/api/agent-chat/upload", files={"file": (name, data, mime)}, headers=API_HEADERS)
    assert res.status_code == 200, res.text
    return res.json()["attachment"]


def test_upload_and_serve_attachment():
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    att = _upload(data=png)
    assert att["id"].startswith("f_")
    assert att["name"] == "사진 테스트.png"
    assert att["mime"] == "image/png"
    assert att["size"] == len(png)
    assert att["url"] == f"/api/agent-chat/files/{att['id']}"

    # Serving requires auth...
    assert client.get(att["url"]).status_code == 401
    got = client.get(att["url"], headers=API_HEADERS)
    assert got.status_code == 200
    assert got.content == png
    assert got.headers["content-type"].startswith("image/png")
    assert got.headers["content-disposition"].startswith("inline")

    # ...but <img>/<video> tags can pass the session token as ?token=
    token, _ = relay._sign_session("rth1522@gmail.com")
    assert client.get(f"{att['url']}?token={token}").content == png
    assert client.get(f"{att['url']}?token=bad.token").status_code == 401

    # Download mode and unknown ids
    dl = client.get(f"{att['url']}?download=1", headers=API_HEADERS)
    assert dl.headers["content-disposition"].startswith("attachment")
    assert client.get("/api/agent-chat/files/f_" + "0" * 32, headers=API_HEADERS).status_code == 404


def test_upload_requires_auth():
    res = client.post("/api/agent-chat/upload", files={"file": ("a.txt", b"hi", "text/plain")})
    assert res.status_code == 401


def test_upload_rejects_oversize(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    big = b"0" * (1024 * 1024 + 10)
    res = client.post("/api/agent-chat/upload", files={"file": ("big.bin", big, "application/octet-stream")}, headers=API_HEADERS)
    assert res.status_code == 413


def test_upload_rejects_empty_and_sanitizes_name():
    empty = client.post("/api/agent-chat/upload", files={"file": ("empty.txt", b"", "text/plain")}, headers=API_HEADERS)
    assert empty.status_code == 422
    att = _upload(name="../../etc/pa:ss wd.txt", data=b"hello", mime="text/plain")
    assert "/" not in att["name"] and "\\" not in att["name"] and ":" not in att["name"]


def test_send_message_with_attachments_only_and_with_text():
    pdf = _upload(name="보고서.pdf", data=b"%PDF-1.4 test", mime="application/pdf")

    # File only, no text
    only = client.post(
        "/api/muse-chat/send",
        json={"message": "", "source": "agent-room", "meeting_turns": 1,
              "attachments": [{"id": pdf["id"], "name": pdf["name"], "mime": pdf["mime"], "size": pdf["size"]}]},
        headers=API_HEADERS,
    )
    assert only.status_code == 200, only.text
    item = only.json()["item"]
    assert item["attachments"][0]["id"] == pdf["id"]
    assert "보고서.pdf" in item["message"]

    # Text + file
    both = client.post(
        "/api/muse-chat/send",
        json={"message": "이 서류 봐줘", "meeting_turns": 1, "attachments": [{"id": pdf["id"]}]},
        headers=API_HEADERS,
    )
    assert both.status_code == 200
    item2 = both.json()["item"]
    assert item2["message"] == "이 서류 봐줘"
    assert item2["attachments"][0]["name"] == "보고서.pdf"
    assert item2["attachments"][0]["size"] == len(b"%PDF-1.4 test")
    assert item2["attachments"][0]["url"] == f"/api/agent-chat/files/{pdf['id']}"

    feed = client.get("/api/agent-chat/feed", headers=API_HEADERS).json()["items"]
    assert [it["id"] for it in feed] == [item["id"], item2["id"]]


def test_send_requires_text_or_attachment():
    assert client.post("/api/muse-chat/send", json={"message": "   "}, headers=API_HEADERS).status_code == 422
    assert client.post("/api/muse-chat/send", json={"message": ""}, headers=API_HEADERS).status_code == 422


def test_gemini_payload_includes_image_inline_data():
    png = b"\x89PNG\r\n\x1a\n" + b"1" * 64
    att = _upload(name="shot.png", data=png)
    atts = [{"id": att["id"], "name": att["name"], "mime": att["mime"], "size": att["size"], "url": att["url"]}]

    payload = relay._build_gemini_payload("뭐가 보여?", atts)
    parts = payload["contents"][0]["parts"]
    inline = next(p for p in parts if "inline_data" in p)["inline_data"]
    assert inline["mime_type"] == "image/png"
    assert base64.b64decode(inline["data"]) == png
    assert "shot.png" in parts[0]["text"]

    # Non-viewable types are described by name only
    txt = _upload(name="memo.txt", data=b"hello", mime="text/plain")
    payload2 = relay._build_gemini_payload("첨부 봐", [{"id": txt["id"], "name": txt["name"], "mime": txt["mime"], "size": 5}])
    assert all("inline_data" not in p for p in payload2["contents"][0]["parts"])
    assert "memo.txt" in payload2["contents"][0]["parts"][0]["text"]


def test_gemini_direct_send_passes_attachments():
    att = _upload(name="방 사진.png", data=b"\x89PNG\r\n\x1a\n" + b"2" * 32)
    captured = {}

    def fake_call(prompt, attachments=None):
        captured["prompt"] = prompt
        captured["attachments"] = attachments
        return "사진 확인 완료"

    with patch("main._call_gemini", side_effect=fake_call):
        res = client.post(
            "/api/muse-chat/send",
            json={"message": "사진 설명해줘", "source": "gemini", "meeting_turns": 1, "attachments": [{"id": att["id"]}]},
            headers=API_HEADERS,
        )
    assert res.status_code == 200
    assert res.json()["item"]["reply"] == "사진 확인 완료"
    assert captured["attachments"][0]["id"] == att["id"]
    assert captured["attachments"][0]["name"] == "방 사진.png"


def test_attachments_follow_meeting_turns_to_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    att = _upload(name="회의 자료.png", data=b"\x89PNG\r\n\x1a\n" + b"3" * 32)
    r1 = client.post("/api/muse-chat/send", json={"message": "이 사진으로 회의", "meeting_turns": 3, "attachments": [{"id": att["id"]}]}, headers=API_HEADERS)
    m1 = r1.json()["item"]
    r2 = client.post("/api/muse-chat/reply", json={"id": m1["id"], "reply": "뮤즈 1턴"}, headers=API_HEADERS)
    m2 = r2.json()["next_item"]
    assert m2["attachments"][0]["id"] == att["id"]

    captured = {}
    def fake_call(prompt, attachments=None):
        captured["attachments"] = attachments
        return "제미나이 3턴"
    with patch("main._call_gemini", side_effect=fake_call):
        r3 = client.post("/api/muse-chat/reply", json={"id": m2["id"], "reply": "피클 2턴"}, headers=API_HEADERS)
    assert r3.status_code == 200
    assert captured["attachments"][0]["id"] == att["id"]


def test_gemini_payload_uses_configured_system_instruction():
    payload = relay._build_gemini_payload("안녕")
    text = payload["systemInstruction"]["parts"][0]["text"]
    assert text == relay.GEMINI_SYSTEM_INSTRUCTION
    assert text.startswith("너는 유태현(1987년생, 공인중개사)의 'AI 비서실'에 합류한 Gemini야.")
    assert "결론 먼저(Result-first)" in text
    assert "날카롭게 교차 검증" in text
    # 첨부가 있어도 시스템 프롬프트는 그대로 유지된다
    txt = _upload(name="note.txt", data=b"hello", mime="text/plain")
    payload2 = relay._build_gemini_payload("첨부 봐", [{"id": txt["id"], "name": txt["name"], "mime": txt["mime"], "size": 5}])
    assert payload2["systemInstruction"]["parts"][0]["text"] == relay.GEMINI_SYSTEM_INSTRUCTION


class _FakeResp:
    def __init__(self, body):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(req, code):
    import io
    import urllib.error
    return urllib.error.HTTPError(req.full_url, code, "error", {}, io.BytesIO(b'{"error":"overloaded"}'))


def _text_body(text):
    import json as _json
    return _FakeResp(_json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]}).encode("utf-8"))


def test_call_gemini_sends_system_instruction_and_falls_back(monkeypatch):
    import json as _json

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(relay.time, "sleep", lambda _s: None)
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append((req.full_url, _json.loads(req.data.decode("utf-8")), timeout))
        # primary fails twice (initial + retry), then fallback answers
        if len(sent) <= 2:
            raise _http_error(req, 503)
        return _text_body("폴백 응답")

    monkeypatch.setattr(relay.urllib.request, "urlopen", fake_urlopen)
    out = relay._call_gemini("테스트 지시")
    assert out == "폴백 응답"
    assert len(sent) == 3
    assert sent[0][0].endswith("/gemini-3.7-flash:generateContent")
    assert sent[1][0].endswith("/gemini-3.7-flash:generateContent")
    assert sent[2][0].endswith("/gemini-flash-lite-latest:generateContent")
    for _, payload, timeout in sent:
        assert timeout == 25
        assert payload["systemInstruction"]["parts"][0]["text"] == relay.GEMINI_SYSTEM_INSTRUCTION
        assert payload["contents"][0]["parts"][-1]["text"] == "테스트 지시"


def test_gemini_payload_sets_max_output_tokens():
    payload = relay._build_gemini_payload("안녕")
    assert payload["generationConfig"]["maxOutputTokens"] >= 4096
    assert payload["generationConfig"]["maxOutputTokens"] == relay.GEMINI_MAX_OUTPUT_TOKENS


def test_call_gemini_joins_text_parts_and_skips_thought(monkeypatch):
    import json as _json

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(relay.time, "sleep", lambda _s: None)
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append(req.full_url)
        body = {
            "candidates": [{
                "content": {
                    "parts": [
                        {"thought": True, "text": "내부 사고 과정"},
                        {"text": "첫째 문장. "},
                        {"text": "둘째 문장."},
                    ]
                }
            }]
        }
        return _FakeResp(_json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(relay.urllib.request, "urlopen", fake_urlopen)
    out = relay._call_gemini("테스트 지시")
    assert out == "첫째 문장. 둘째 문장."
    assert "내부 사고 과정" not in out
    assert len(sent) == 1


def test_call_gemini_retries_primary_on_503_then_succeeds(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    sleeps = []
    monkeypatch.setattr(relay.time, "sleep", lambda s: sleeps.append(s))
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append(req.full_url)
        if len(sent) == 1:
            raise _http_error(req, 503)
        return _text_body("재시도 후 정상 응답입니다.")

    monkeypatch.setattr(relay.urllib.request, "urlopen", fake_urlopen)
    out = relay._call_gemini("테스트 지시")
    assert out == "재시도 후 정상 응답입니다."
    assert len(sent) == 2
    assert all(u.endswith("/gemini-3.7-flash:generateContent") for u in sent)
    assert len(sleeps) == 1 and 0 < sleeps[0] <= 2.0


def test_call_gemini_retries_primary_on_429_then_succeeds(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(relay.time, "sleep", lambda _s: None)
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append(req.full_url)
        if len(sent) == 1:
            raise _http_error(req, 429)
        return _text_body("429 재시도 성공")

    monkeypatch.setattr(relay.urllib.request, "urlopen", fake_urlopen)
    out = relay._call_gemini("테스트 지시")
    assert out == "429 재시도 성공"
    assert len(sent) == 2
    assert all(u.endswith("/gemini-3.7-flash:generateContent") for u in sent)
