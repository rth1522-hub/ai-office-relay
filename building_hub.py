"""건축HUB(건축물대장) API 연동.

주소 문자열을 법정동코드로 바꾸고, 표제부·층별개요·지역지구구역을 조회한다.
외부 지오코딩 없이도 동작하도록 행정표준코드 법정동코드 전체(현존)를
data/legal_dongs.json 에 담아 두고, 카카오 REST 키가 있으면 도로명 주소 보정에만 쓴다.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

HUB_BASE = "https://apis.data.go.kr/1613000/BldRgstHubService"
NOTICE = "위반건축물 표기는 공공데이터 API에 제공되지 않으므로 최종 계약 전 세움터 원본 발급으로 확인하세요."

_DATA_PATH = Path(__file__).resolve().parent / "data" / "legal_dongs.json"

_lock = threading.Lock()
_dong_table: Optional[dict] = None
_dong_name_index: Optional[dict] = None
_sgg_name_index: Optional[dict] = None
_dong_list_cache: dict[str, tuple[float, list[dict]]] = {}
_DONG_CACHE_TTL = 6 * 3600


class HubError(Exception):
    """건축HUB 호출 실패. status 는 HTTP 상태 코드로 그대로 쓴다."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.message = message
        self.status = status


# ---------------------------------------------------------------------------
# 법정동코드 테이블
# ---------------------------------------------------------------------------


def _clean_dong_name(name: str) -> str:
    return re.sub(r"\(.*?\)", "", name).strip()


def _load_table() -> dict:
    global _dong_table, _dong_name_index, _sgg_name_index
    if _dong_table is not None:
        return _dong_table
    with _lock:
        if _dong_table is not None:
            return _dong_table
        raw = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
        sigungu: dict[str, str] = raw.get("sigungu", {})
        dong: dict[str, str] = raw.get("dong", {})

        # 동 이름 -> [법정동코드 10자리, ...]
        dong_index: dict[str, list[str]] = {}
        for code, name in dong.items():
            dong_index.setdefault(_clean_dong_name(name), []).append(code)
        # 시군구 짧은 이름(예: 종로구, 청원구) -> [시군구코드 5자리, ...]
        # 시도 단위 코드(서울특별시 등, 이름이 한 토큰)는 제외한다.
        sgg_index: dict[str, list[str]] = {}
        for code, full in sigungu.items():
            parts = full.split()
            if len(parts) < 2:
                continue
            for key in {full, parts[-1]}:
                sgg_index.setdefault(key, []).append(code)

        _dong_table = {"sigungu": sigungu, "dong": dong}
        _dong_name_index = dong_index
        _sgg_name_index = sgg_index
        return _dong_table


def legal_dong_count() -> int:
    return len(_load_table()["dong"])


def _sido_of(sigungu_cd: str) -> str:
    full = _load_table()["sigungu"].get(sigungu_cd, "")
    return full.split()[0] if full else ""


def _match_region(tokens: list[str]) -> tuple[Optional[str], Optional[str]]:
    """주소 토큰에서 (법정동코드, 시군구코드) 를 찾는다."""

    table = _load_table()
    dong_idx = _dong_name_index or {}
    sgg_idx = _sgg_name_index or {}

    # 1) 시군구 후보 (뒤에서부터; '중구' 처럼 흔한 이름은 시도 토큰으로 좁힌다)
    sgg_candidates: list[str] = []
    for tok in tokens:
        if tok in sgg_idx:
            sgg_candidates.extend(sgg_idx[tok])
    if sgg_candidates and len(set(sgg_candidates)) > 1:
        sido_hint = next((t for t in tokens if t.endswith(("특별시", "광역시", "특별자치시", "도", "시"))
                          and t not in ("시",)), "")
        if sido_hint:
            narrowed = [c for c in sgg_candidates if _sido_of(c).startswith(sido_hint[:2])]
            if narrowed:
                sgg_candidates = narrowed
    sgg_set = set(sgg_candidates)

    # 2) 법정동 후보 — 번지에 가장 가까운(뒤쪽) 동 이름을 우선한다.
    def _codes_for(tok: str) -> list[str]:
        codes = dong_idx.get(tok, [])
        if codes:
            return codes
        m = re.match(r"^([가-힣0-9]+?(?:동|가|리|읍|면))\s*\d", tok)
        if m:
            return dong_idx.get(m.group(1), [])
        return []

    dong_hits: list[str] = []
    for tok in reversed(tokens):
        codes = _codes_for(tok)
        if codes:
            dong_hits = codes
            break

    if dong_hits:
        if sgg_set:
            narrowed = [c for c in dong_hits if c[:5] in sgg_set]
            if narrowed:
                dong_hits = narrowed
        # 같은 이름이 여러 곳이면 첫 후보를 쓰되, 시도까지 맞는 것을 우선
        dong_code = dong_hits[0]
        return dong_code, dong_code[:5]

    if sgg_set:
        return None, sorted(sgg_set)[0]
    return None, None


_JIBUN_RE = re.compile(r"^(\d+)(?:-(\d+))?$")


def _full_legal_name(code10: str) -> str:
    """법정동코드 -> '시도 시군구 (읍면) 동/리' 표시용 이름."""
    table = _load_table()
    name = _clean_dong_name(table["dong"].get(code10, ""))
    sgg = table["sigungu"].get(code10[:5], "")
    if name.endswith("리"):
        parent = table["dong"].get(code10[:8] + "00", "")
        parent_name = _clean_dong_name(parent)
        if parent_name and parent_name.endswith(("읍", "면")) and parent_name != name:
            return f"{sgg} {parent_name} {name}".strip()
    return f"{sgg} {name}".strip()


_ROAD_RE = re.compile(r"^(.*?(?:로|길)\d*(?:-\d+)?)$")


def _split_address(address: str) -> dict:
    """주소 문자열을 시군구/동/지번/도로명 조각으로 나눈다(오프라인)."""

    raw = (address or "").strip()
    if not raw:
        return {"reason": "주소가 비어 있습니다."}

    paren_dong = re.findall(r"\(([^)]+)\)", raw)
    text = re.sub(r"\([^)]*\)", " ", raw)
    text = text.replace("번지", " ").replace(",", " ")
    tokens = [t for t in re.split(r"\s+", text) if t]

    # 도로명 토큰(…로/…길) 뒤에 건물번호가 오면 그것은 지번이 아니라 건물번호다.
    road, road_no, road_idx = "", "", -1
    for i, tok in enumerate(tokens):
        if re.search(r"(로|길)\d*(?:-\d+)?$", tok) and len(tok) > 1:
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            if _JIBUN_RE.match(nxt or ""):
                road, road_no, road_idx = tok, nxt, i

    plat_gb, bun, ji = "0", "", ""
    jibun_idx = -1
    for i in range(len(tokens) - 1, -1, -1):
        if i == road_idx + 1:
            continue
        tok = tokens[i]
        m = _JIBUN_RE.match(tok)
        if m:
            bun, ji, jibun_idx = m.group(1), m.group(2) or "0", i
            break
        m = re.match(r"^산(\d+)(?:-(\d+))?$", tok)
        if m:
            plat_gb, bun, ji, jibun_idx = "1", m.group(1), m.group(2) or "0", i
            break

    stop = jibun_idx if jibun_idx >= 0 else len(tokens)
    if road_idx >= 0:
        stop = min(stop, road_idx) if stop > road_idx else stop
    search_tokens = tokens[:stop]
    for p in paren_dong:
        for t in re.split(r"\s+", p):
            if t and t not in search_tokens:
                search_tokens.append(t)

    dong_code, sigungu_cd = _match_region(search_tokens)
    return {
        "tokens": tokens,
        "parenDong": paren_dong,
        "dongCode": dong_code,
        "sigunguCd": sigungu_cd,
        "road": road,
        "roadNo": road_no,
        "platGbCd": plat_gb,
        "bun": bun,
        "ji": ji,
        "jibun": f"{'산' if plat_gb == '1' else ''}{bun}{'-' + ji if ji and ji != '0' else ''}" if bun else "",
    }


def _result_from(dong_code: str, bun: str, ji: str, plat_gb: str, road: str = "", via: str = "jibun") -> dict:
    table = _load_table()
    legal_full = _full_legal_name(dong_code)
    jibun = f"{'산' if plat_gb == '1' else ''}{bun}{'-' + ji if ji and ji != '0' else ''}" if bun else ""
    return {
        "resolved": bool(bun),
        "via": via,
        "sigunguCd": dong_code[:5],
        "bjdongCd": dong_code[5:],
        "legalDongCd": dong_code,
        "sigungu": table["sigungu"].get(dong_code[:5], ""),
        "dong": _clean_dong_name(table["dong"].get(dong_code, "")),
        "fullDong": legal_full,
        "bun": bun.zfill(4) if bun else "",
        "ji": (ji or "0").zfill(4) if bun else "",
        "platGbCd": plat_gb,
        "jibun": jibun,
        "fullJibun": f"{legal_full} {jibun}".strip() if bun else "",
        "road": road,
    }


def parse_address(address: str) -> dict:
    """주소 문자열 -> 법정동코드/지번. 실패하면 resolved=False 와 이유를 담아 돌려준다."""

    parts = _split_address(address)
    if "reason" in parts:
        return {"resolved": False, "reason": parts["reason"]}

    dong_code = parts["dongCode"]
    sigungu_cd = parts["sigunguCd"]
    road = parts["road"]
    is_road = bool(road and parts["roadNo"])

    if not dong_code:
        hint = "주소에 법정동(예: 연지동)이 있어야 지번을 찾을 수 있습니다."
        if is_road:
            hint = ("도로명 주소만으로는 지번을 알 수 없습니다. "
                    f"'{road} {parts['roadNo']} (동이름)' 처럼 법정동을 함께 적거나 '📍 지번 추정'을 사용하세요.")
        return {
            "resolved": False,
            "sigunguCd": sigungu_cd,
            "sigungu": _load_table()["sigungu"].get(sigungu_cd or "", ""),
            "road": road,
            "roadAddress": is_road,
            "needsJibun": not parts["bun"],
            "reason": hint,
        }

    if is_road and not parts["bun"]:
        # 도로명 주소: 동은 알지만 지번은 아직 모른다. lookup 단계에서 동 목록으로 찾는다.
        out = _result_from(dong_code, "", "", "0", road=road)
        out.update({
            "resolved": False,
            "roadAddress": True,
            "roadNo": parts["roadNo"],
            "needsJibun": True,
            "reason": "도로명 주소의 지번을 찾는 중입니다.",
        })
        return out

    if not parts["bun"]:
        out = _result_from(dong_code, "", "", "0", road=road)
        out["reason"] = "지번(번-지)이 없습니다."
        return out

    return _result_from(dong_code, parts["bun"], parts["ji"], parts["platGbCd"], road=road)


def resolve_road_in_dong(sigungu_cd: str, bjdong_cd: str, road: str, road_no: str) -> Optional[dict]:
    """동 안의 건축물대장 도로명 주소로 지번을 역추적한다."""

    target = f"{road} {road_no}"
    try:
        buildings = _dong_buildings(sigungu_cd, bjdong_cd)
    except HubError:
        return None
    for b in buildings:
        new_plc = re.sub(r"\s+", " ", str(b.get("newPlatPlc") or ""))
        if target in new_plc:
            return {
                "bun": str(b.get("bun") or "").zfill(4),
                "ji": str(b.get("ji") or "0000").zfill(4),
                "platGbCd": str(b.get("platGbCd") or "0"),
                "address": (b.get("platPlc") or "").strip(),
            }
    return None


# ---------------------------------------------------------------------------
# API 호출
# ---------------------------------------------------------------------------


def get_api_key() -> str:
    return os.environ.get("DATA_GO_KR_API_KEY", "").strip()


def _hub_request(op: str, params: dict, timeout: int = 12) -> dict:
    key = get_api_key()
    if not key:
        raise HubError(
            "DATA_GO_KR_API_KEY 환경변수 미설정 — Render 대시보드 Environment에 공공데이터포털 인증키를 넣어주세요.",
            status=503,
        )
    query = [f"serviceKey={urllib.parse.quote(key, safe='')}"]
    for k, v in params.items():
        query.append(f"{k}={urllib.parse.quote(str(v), safe='')}")
    query.append("_type=json")
    url = f"{HUB_BASE}/{op}?" + "&".join(query)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")[:200]
        except Exception:
            pass
        if exc.code in (401, 403):
            raise HubError("공공데이터포털 인증키가 거부되었습니다(활용신청 상태 확인 필요).", status=502)
        raise HubError(f"건축HUB 응답 오류({exc.code}) {body}".strip(), status=502)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HubError(f"건축HUB 연결 실패: {type(exc).__name__}", status=504)
    except json.JSONDecodeError:
        raise HubError("건축HUB 응답을 해석하지 못했습니다.", status=502)

    header = (payload.get("response") or {}).get("header") or {}
    code = str(header.get("resultCode", ""))
    if code not in ("00", "0"):
        msg = header.get("resultMsg", "알 수 없는 오류")
        raise HubError(f"건축HUB 오류: {msg} ({code})", status=502)
    return (payload.get("response") or {}).get("body") or {}


def _items(body: dict) -> list[dict]:
    items = (body.get("items") or {}).get("item")
    if items is None:
        return []
    if isinstance(items, dict):
        return [items]
    return [i for i in items if isinstance(i, dict)]


def fetch_title(sigungu_cd: str, bjdong_cd: str, bun: str = "", ji: str = "",
                plat_gb: str = "0", page: int = 1, rows: int = 100) -> dict:
    params = {
        "sigunguCd": sigungu_cd,
        "bjdongCd": bjdong_cd,
        "numOfRows": rows,
        "pageNo": page,
    }
    if bun:
        params.update({"bun": bun, "ji": ji or "0000", "platGbCd": plat_gb})
    return _hub_request("getBrTitleInfo", params)


def fetch_floors(sigungu_cd: str, bjdong_cd: str, bun: str, ji: str, plat_gb: str = "0") -> list[dict]:
    body = _hub_request("getBrFlrOulnInfo", {
        "sigunguCd": sigungu_cd, "bjdongCd": bjdong_cd,
        "bun": bun, "ji": ji or "0000", "platGbCd": plat_gb,
        "numOfRows": 200, "pageNo": 1,
    })
    return _items(body)


def fetch_jijigu(sigungu_cd: str, bjdong_cd: str, bun: str, ji: str, plat_gb: str = "0") -> list[dict]:
    body = _hub_request("getBrJijiguInfo", {
        "sigunguCd": sigungu_cd, "bjdongCd": bjdong_cd,
        "bun": bun, "ji": ji or "0000", "platGbCd": plat_gb,
        "numOfRows": 50, "pageNo": 1,
    })
    return _items(body)


def _fmt_date(value: str) -> str:
    v = re.sub(r"[^0-9]", "", str(value or ""))
    if len(v) == 8:
        return f"{v[:4]}-{v[4:6]}-{v[6:]}"
    return str(value or "").strip()


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).replace(",", "").strip()
    if not text:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(m.group(0)) if m else None


def summarize_title(item: dict) -> str:
    parts = []
    tot = _positive(item.get("totArea"))
    if tot:
        parts.append(f"연면적 {tot:,.2f}㎡")
    grnd = item.get("grndFlrCnt") or 0
    ugrnd = item.get("ugrndFlrCnt") or 0
    if grnd or ugrnd:
        parts.append(f"지상{grnd}층" + (f"/지하{ugrnd}층" if ugrnd else ""))
    for key in ("strctCdNm", "mainPurpsCdNm"):
        value = str(item.get(key) or "").strip()
        if value:
            parts.append(value)
    if _date_key(item.get("useAprDay")):
        parts.append(f"사용승인 {_fmt_date(item['useAprDay'])}")
    return " · ".join(parts)


def _positive(value: Any) -> Optional[float]:
    """0 은 원본 데이터에 값이 없는 경우가 많아 '없음'으로 본다."""
    num = _num(value)
    if num is None or num <= 0:
        return None
    return num


def _pick_main(buildings: list[dict]) -> dict:
    for b in buildings:
        if b.get("mainAtchGbCdNm") == "주건축물":
            return b
    return buildings[0] if buildings else {}


def lookup_ledger(address: str) -> dict:
    """주소 -> 표제부·층별개요·지역지구구역. 3개 오퍼레이션을 병렬로 부른다."""

    started = time.time()
    parsed = parse_address(address)

    # 도로명 주소는 같은 동의 건축물대장에서 지번을 역추적한다.
    if not parsed.get("resolved") and parsed.get("roadAddress") and parsed.get("dong"):
        hit = resolve_road_in_dong(parsed["sigunguCd"], parsed["bjdongCd"],
                                   parsed.get("road", ""), parsed.get("roadNo", ""))
        if hit:
            rebuilt = _result_from(parsed["sigunguCd"] + parsed["bjdongCd"],
                                   hit["bun"].lstrip("0") or "0",
                                   hit["ji"].lstrip("0") or "0",
                                   hit["platGbCd"], road=parsed.get("road", ""), via="road")
            parsed = rebuilt

    if not parsed.get("resolved"):
        return {"ok": False, "resolved": False, "address": parsed,
                "message": parsed.get("reason", "주소를 확인할 수 없습니다.")}

    sg, bj = parsed["sigunguCd"], parsed["bjdongCd"]
    bun, ji, gb = parsed["bun"], parsed["ji"], parsed["platGbCd"]

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_title = ex.submit(fetch_title, sg, bj, bun, ji, gb, 1, 50)
        f_floors = ex.submit(fetch_floors, sg, bj, bun, ji, gb)
        f_jijigu = ex.submit(fetch_jijigu, sg, bj, bun, ji, gb)
        title_body = f_title.result()
        floors = f_floors.result()
        jijigu = f_jijigu.result()

    buildings = _items(title_body)
    total = int(title_body.get("totalCount") or 0)
    if not buildings:
        return {
            "ok": True, "resolved": True, "found": False, "address": parsed,
            "message": f"{parsed.get('fullJibun')} 지번의 건축물대장이 없습니다 (나대지이거나 지번 확인 필요).",
            "notice": NOTICE, "elapsedMs": int((time.time() - started) * 1000),
        }

    main = _pick_main(buildings)
    fields = {
        "bldNm": (main.get("bldNm") or "").strip() or (main.get("dongNm") or "").strip(),
        "platPlc": (main.get("platPlc") or "").strip(),
        "newPlatPlc": (main.get("newPlatPlc") or "").strip(),
        "platArea": _positive(main.get("platArea")),
        "totArea": _positive(main.get("totArea")),
        "archArea": _positive(main.get("archArea")),
        "bcRat": _positive(main.get("bcRat")),
        "vlRat": _positive(main.get("vlRat")),
        "grndFlrCnt": main.get("grndFlrCnt"),
        "ugrndFlrCnt": main.get("ugrndFlrCnt"),
        "strctCdNm": (main.get("strctCdNm") or "").strip(),
        "etcStrct": (main.get("etcStrct") or "").strip(),
        "mainPurpsCdNm": (main.get("mainPurpsCdNm") or "").strip(),
        "etcPurps": (main.get("etcPurps") or "").strip(),
        "useAprDay": _fmt_date(main.get("useAprDay")),
        "totPkngCnt": main.get("totPkngCnt"),
        "rideUseElvtCnt": main.get("rideUseElvtCnt"),
        "hhldCnt": main.get("hhldCnt"),
        "heit": _positive(main.get("heit")),
        "regstrGbCdNm": (main.get("regstrGbCdNm") or "").strip(),
        "mgmBldrgstPk": main.get("mgmBldrgstPk"),
    }

    floor_rows = []
    for f in floors:
        floor_rows.append({
            "flrNoNm": (f.get("flrNoNm") or "").strip(),
            "mainPurpsCdNm": (f.get("mainPurpsCdNm") or "").strip(),
            "etcPurps": (f.get("etcPurps") or "").strip(),
            "strctCdNm": (f.get("strctCdNm") or "").strip(),
            "area": _num(f.get("area")),
        })

    zones = []
    for z in jijigu:
        label = (z.get("jijiguCdNm") or "").strip()
        etc = (z.get("etcJijigu") or "").strip()
        value = etc or (label if label and label != " " else "")
        kind = (z.get("jijiguGbCdNm") or "").strip()
        if value:
            zones.append({"name": value, "kind": kind})

    return {
        "ok": True,
        "resolved": True,
        "found": True,
        "address": parsed,
        "buildingCount": total,
        "buildings": [
            {
                "bldNm": (b.get("bldNm") or "").strip(),
                "mainAtchGbCdNm": (b.get("mainAtchGbCdNm") or "").strip(),
                "totArea": _num(b.get("totArea")),
                "useAprDay": _fmt_date(b.get("useAprDay")),
                "mgmBldrgstPk": b.get("mgmBldrgstPk"),
            }
            for b in buildings[:10]
        ],
        "title": fields,
        "floors": floor_rows,
        "zones": zones,
        "summary": summarize_title(main),
        "notice": NOTICE,
        "elapsedMs": int((time.time() - started) * 1000),
    }


# ---------------------------------------------------------------------------
# 지번 추정 (동 + 스펙 -> 후보 건물)
# ---------------------------------------------------------------------------


def _dong_buildings(sigungu_cd: str, bjdong_cd: str, max_pages: int = 4, rows: int = 500) -> list[dict]:
    key = f"{sigungu_cd}{bjdong_cd}"
    now = time.time()
    with _lock:
        cached = _dong_list_cache.get(key)
        if cached and now - cached[0] < _DONG_CACHE_TTL:
            return cached[1]
    out: list[dict] = []
    page = 1
    while page <= max_pages:
        body = fetch_title(sigungu_cd, bjdong_cd, page=page, rows=rows)
        items = _items(body)
        out.extend(items)
        total = int(body.get("totalCount") or 0)
        if not items or len(out) >= total:
            break
        page += 1
    with _lock:
        _dong_list_cache[key] = (now, out)
    return out


def _date_key(value: str) -> str:
    return re.sub(r"[^0-9]", "", str(value or ""))


def _pct_diff(a: float, b: float) -> float:
    if not a or not b:
        return 100.0
    return abs(a - b) / max(a, b) * 100.0


def score_candidate(item: dict, want: dict) -> tuple[int, list[str]]:
    score = 0
    matched: list[str] = []

    want_date = _date_key(want.get("useAprDay"))
    have_date = _date_key(item.get("useAprDay"))
    if want_date and have_date:
        if want_date == have_date:
            score += 40
            matched.append("사용승인일 일치")
        elif want_date[:4] == have_date[:4]:
            score += 25
            matched.append("사용승인 연도 일치")
    elif want_date and not have_date:
        pass

    want_tot = _num(want.get("totArea"))
    have_tot = _num(item.get("totArea"))
    if want_tot and have_tot:
        d = _pct_diff(want_tot, have_tot)
        if d <= 1:
            score += 30
            matched.append("연면적 일치")
        elif d <= 5:
            score += 22
            matched.append("연면적 근접")
        elif d <= 10:
            score += 12
            matched.append("연면적 비슷")
        elif d <= 20:
            score += 4

    want_plat = _num(want.get("platArea"))
    have_plat = _num(item.get("platArea"))
    if want_plat and have_plat:
        d = _pct_diff(want_plat, have_plat)
        if d <= 2:
            score += 20
            matched.append("대지면적 일치")
        elif d <= 7:
            score += 13
            matched.append("대지면적 근접")
        elif d <= 15:
            score += 6

    want_g, want_u = _num(want.get("grndFlrCnt")), _num(want.get("ugrndFlrCnt"))
    have_g, have_u = _num(item.get("grndFlrCnt")), _num(item.get("ugrndFlrCnt"))
    if want_g and have_g and int(want_g) == int(have_g):
        score += 10
        matched.append("지상층수 일치")
        if want_u is not None and have_u is not None and int(want_u) == int(have_u):
            score += 5
            matched.append("지하층수 일치")
    elif want_g and have_g and abs(int(want_g) - int(have_g)) <= 1:
        score += 4

    want_strct = (want.get("strct") or "").strip()
    have_strct = (item.get("strctCdNm") or "").strip()
    if want_strct and have_strct and (want_strct[:2] in have_strct or have_strct[:2] in want_strct):
        score += 5
        matched.append("구조 일치")

    want_purps = (want.get("mainPurps") or "").strip()
    have_purps = (item.get("mainPurpsCdNm") or "").strip()
    if want_purps and have_purps and (want_purps[:3] in have_purps or have_purps[:3] in want_purps):
        score += 5
        matched.append("주용도 일치")

    return score, matched


def estimate_address(dong: str, gu: str = "", **want: Any) -> dict:
    """동 이름 + 건물 스펙으로 지번 후보를 찾는다."""

    started = time.time()
    query = " ".join(x for x in [gu, dong] if x)
    parsed = parse_address(query)
    if not parsed.get("sigunguCd"):
        return {"ok": False, "confirmed": False, "message": f"'{query}' 의 법정동을 찾지 못했습니다.", "candidates": []}

    sg, bj = parsed["sigunguCd"], parsed["bjdongCd"]
    if not bj:
        return {"ok": False, "confirmed": False,
                "message": f"'{query}' 는 동 단위 주소가 아닙니다. 동 이름(예: 연지동)을 넣어주세요.",
                "candidates": []}

    buildings = _dong_buildings(sg, bj)
    if not buildings:
        return {"ok": True, "confirmed": False, "address": parsed,
                "message": f"{parsed.get('sigungu')} {parsed.get('dong')} 에 건축물대장이 없습니다.",
                "candidates": [], "elapsedMs": int((time.time() - started) * 1000)}

    scored = []
    for item in buildings:
        score, matched = score_candidate(item, want)
        if score <= 0:
            continue
        scored.append({
            "score": score,
            "matched": matched,
            "bldNm": (item.get("bldNm") or "").strip(),
            "address": (item.get("platPlc") or "").strip(),
            "road": (item.get("newPlatPlc") or "").strip(),
            "platArea": _num(item.get("platArea")),
            "totArea": _num(item.get("totArea")),
            "grndFlrCnt": item.get("grndFlrCnt"),
            "ugrndFlrCnt": item.get("ugrndFlrCnt"),
            "mainPurpsCdNm": (item.get("mainPurpsCdNm") or "").strip(),
            "strctCdNm": (item.get("strctCdNm") or "").strip(),
            "useAprDay": _fmt_date(item.get("useAprDay")),
        })
    scored.sort(key=lambda c: c["score"], reverse=True)

    confirmed = False
    if scored:
        top = scored[0]
        second = scored[1] if len(scored) > 1 else None
        if top["score"] >= 85 and (second is None or top["score"] - second["score"] >= 20):
            confirmed = True

    return {
        "ok": True,
        "confirmed": confirmed,
        "address": parsed,
        "scanned": len(buildings),
        "best": scored[0] if scored else None,
        "candidates": scored[:3],
        "notice": NOTICE,
        "elapsedMs": int((time.time() - started) * 1000),
    }
