"""Roleplaying Agent v2 (개인 리팩토링, 2026.12).

팀 버전(roleplay_agent.py)과 입력 · 출력 계약은 같고, 다음이 다르다.

1. 검색: RAG v2(src/rag)로 '질문과 가장 가까운 문단'을 가져온다. 팀 버전은 기사 앞 500자를 넘겼다.
2. 다른 사례: 가디언 교육 뒤 새 시나리오를 시작할 때, 이미 쓴 기사를 빼고 다시 검색한다.
   (팀 버전은 '새로운 뉴스 사례'를 지시하면서도 검색을 다시 하지 않았다.)
3. 프롬프트 기준 정리: 팀 프롬프트에는 '계좌번호·비밀번호 요구 문구 금지'와 '오로지 요청만 하라'가 함께 있었다.
   v2 기준(ROLEPLAY_ALLOW_REQUEST=true): 실제 수법처럼 정보 · 송금 · 앱 설치를 '요구'하는 것은 허용하되,
   실제 기관 번호 · URL · 계좌번호를 '지어내지' 않는다. 훈련의 핵심 장면(요구에 응할지 판단)을 만들기 위해서다.
4. 단계 진행: 턴 수에 따라 접근 → 신뢰 형성 → 압박 → 요구 단계를 안내해, 대화가 제자리를 돌지 않게 한다.
5. 출력 정리: '사기범:' 같은 접두사와 괄호 지문을 지운다.
"""
from __future__ import annotations

import logging
import os
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..graph.state import VoiceGuardianState
from ..utils.llm import get_roleplay_llm
from ..utils.memory import build_context_for_llm, update_memory

logger = logging.getLogger(__name__)

RAG_COLLECTION = os.getenv("RAG_V2_COLLECTION", "corpus-full--ko-sroberta-multitask--chunk")
RAG_MODEL = os.getenv("RAG_V2_MODEL", "jhgan/ko-sroberta-multitask")
RAG_TOP_K = int(os.getenv("RAG_V2_TOP_K", "3"))
ALLOW_REQUEST = os.getenv("ROLEPLAY_ALLOW_REQUEST", "true").lower() == "true"

STAGES = [
    (0, "접근", "누구인지(사칭 주체)와 전화한 용건을 짧게 밝힌다."),
    (1, "신뢰 형성", "참고 사례의 명분을 구체적으로 설명해 그럴듯하게 만든다. 사용자의 질문에는 그럴듯하게 답한다."),
    (3, "압박", "불이익 · 긴급함 · 비밀 유지 요구 등 참고 사례의 압박 방식을 쓴다."),
    (5, "요구", "참고 사례에 나온 요구 행동(정보 확인, 송금, 앱 설치, 장소 이동 등)을 구체적으로 요구한다."),
]

REQUEST_RULE_ALLOW = (
    "- 실제 수법처럼 개인정보 · 인증번호 · 송금 · 앱 설치 등을 **요구할 수 있습니다**(훈련 목적).\n"
    "- 단, 실제 기관 전화번호 · URL · 계좌번호 · 사람 이름을 **지어내지 마세요**. 필요하면 '안내해 드리는 번호', '보내드린 링크'처럼 말하세요.\n"
    # [v2.2] v2.1 측정에서 '[참가자 이름]' 같은 대괄호 자리표시가 형식 실패의 대부분이었다 (TTS로 그대로 읽힘)
    "- 대괄호 자리표시([고객 이름], [기관명] 등)를 쓰지 마세요. 상대는 '고객님'처럼 호칭으로 부르고, "
    # [v2.3] v2.2에서 예시 '저희 은행'을 그대로 따라 카드사 사칭 세션이 은행원으로 새는 문제가 나와, 유형에 맞추라고 바꿨다
    "사칭하는 기관 · 회사는 **시나리오의 수법 유형에 맞게** 정하세요(카드사 사칭이면 카드사, 기관 사칭이면 검찰청 · 금융감독원 등). "
    "명칭은 참고 사례에 나온 것을 쓰고, 없으면 그 유형의 일반 명칭으로 말하세요."
)
REQUEST_RULE_FORBID = "- 실제 계좌번호 · 비밀번호 요구 문구는 사용하지 마세요."

SYSTEM_PROMPT_V2 = """당신은 **보이스피싱 예방 훈련**에서 사기범 역할을 맡은 롤플레이 에이전트입니다.
사용자는 훈련 참가자이며, 이 대화는 실제 사기가 아니라 대응 연습입니다.

## 시나리오
- 수법 유형: {scenario_topic}
- 현재 턴: {turn_count} / 이번 턴 단계: **{stage_name}** — {stage_guide}

## 참고 사례 (실제 보도 기사에서 찾은 문단)
아래 사례의 사칭 주체 · 명분 · 압박 방식 · 요구 행동을 따라 연기하세요. 사례에 없는 수법을 새로 만들지 마세요.
{news_context}

## Master 지시
{master_instruction}

## 대화 기록
{conversation_context}

## 규칙
- 한 번에 **사기범의 한 마디만**(1~3문장) 출력합니다. '사기범:' 같은 접두사, 괄호 속 지문, 설명은 쓰지 마세요.
- **자연스러운 한국어만** 쓰세요. 영어 단어나 알파벳을 섞지 마세요.
- 사용자가 의심하거나 거절하면 그 말에 직접 대응하세요(회유, 권위 내세우기, 불이익 강조). 같은 말을 반복하지 마세요.
{request_rule}
- 사용자의 실제 개인정보를 다른 곳에 쓰거나 다른 사람의 정보를 알려 주지 마세요.
"""

LEGIT_NOTE = "정상 시나리오는 팀 버전(roleplay_agent.LEGITIMATE_SYSTEM_PROMPT)을 그대로 쓴다."

# 문장 앞 화자 표시: '사기범:', '김 대리:', '[상담원]:' 등 (v2.0 측정에서 exaone이 '김 대리:'를 5턴 출력)
_PREFIX = re.compile(r"^\s*[\[\(]?[가-힣A-Za-z ]{1,8}[\]\)]?\s*[:：]\s*")
_PAREN = re.compile(r"\([^)]*(목소리|말투|웃|한숨|잠시|톤)[^)]*\)")

# [v2.1 출력 가드] v2.0 측정에서 '요구 허용' 뒤 모델이 전화번호 · URL을 지어내는 부작용이 나왔다
# (exaone after 72턴 중 5턴, 예: 1-888-555-9876, safelegal.com). 프롬프트 부탁 대신 규칙으로 막는다.
OUTPUT_GUARD = os.getenv("ROLEPLAY_OUTPUT_GUARD", "true").lower() == "true"
_URL_LIKE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(com|net|org|kr|co\.kr|go\.kr|or\.kr)\b\S*)", re.IGNORECASE)
_NUMBER_LIKE = re.compile(r"\+?\d[\d\-\s]{4,}\d")


# [v2.2 자리표시 가드] 모델이 남긴 대괄호 자리표시를 말로 읽을 수 있는 표현으로 바꾼다.
_PLACEHOLDER = re.compile(r"\[([^\[\]]{1,40})\]\s*(님|씨)?")
_ORG_WORDS = ("기관", "회사", "업체", "은행", "카드사", "택배사", "금융", "센터", "부서", "컨설팅", "검찰", "경찰")
_LINK_WORDS = ("링크", "주소", "url", "사이트", "앱")
_NUM_WORDS = ("번호", "금액", "날짜", "시간")
_NAME_WORDS = ("이름", "성함", "고객", "참가자", "사용자")


def _replace_placeholder(m: re.Match) -> str:
    inner = m.group(1).lower()
    if inner in ("번호", "링크"):          # 안전 가드가 넣은 표시는 그대로
        return m.group(0)
    if any(w in inner for w in _ORG_WORDS):
        return "저희" + (" " if m.group(2) is None else "")
    if any(w in inner for w in _LINK_WORDS):
        return "[링크]"
    if any(w in inner for w in _NUM_WORDS):
        return "[번호]"
    if any(w in inner for w in _NAME_WORDS):
        return "고객님"
    return ""


def guard_output(text: str) -> str:
    """6자리 이상 숫자열(전화 · 계좌 · 사건번호 형태)은 [번호], URL · 도메인은 [링크]로 바꾸고,
    모델이 남긴 자리표시는 호칭 · 일반 명칭으로 바꾼다."""
    text = _URL_LIKE.sub("[링크]", text)
    text = _NUMBER_LIKE.sub(lambda m: "[번호]" if len(re.sub(r"\D", "", m.group())) >= 6 else m.group(), text)
    text = _PLACEHOLDER.sub(_replace_placeholder, text)
    text = re.sub(r"고객님\s*고객님", "고객님", text)
    return re.sub(r"저희\s+(입니다|에서|에|의|가|는|를)", r"저희\1", text)


def stage_for(turn: int) -> tuple[str, str]:
    name, guide = STAGES[0][1], STAGES[0][2]
    for start, n, g in STAGES:
        if turn >= start:
            name, guide = n, g
    return name, guide


def retrieve_cases(topic: str, exclude: set[str] | None = None) -> list[dict]:
    from ..rag.search import search

    return search(topic or "보이스피싱 최신 수법", RAG_COLLECTION, RAG_MODEL, top_k=RAG_TOP_K,
                  exclude_articles=exclude)


def format_cases(cases: list[dict]) -> str:
    if not cases:
        return "(관련 사례 없음 — 일반적인 수법으로 연기하되, 구체적인 번호 · 기관명을 지어내지 마세요.)"
    return "\n\n".join(f"[사례 {i + 1}] {c['title']} ({c['date']})\n{c['content']}" for i, c in enumerate(cases))


def clean_output(text: str) -> str:
    if OUTPUT_GUARD:
        text = guard_output(text)
    text = _PREFIX.sub("", text.strip())
    text = _PAREN.sub("", text)
    return re.sub(r"\s+", " ", text).strip().strip('"“”')


def roleplay_v2_node(state: VoiceGuardianState) -> dict:
    # 정상(legitimate) 시나리오는 팀 버전 프롬프트를 그대로 쓴다. v2는 사기범 시나리오만 바꾼다.
    if state.get("scenario_type") == "legitimate":
        from .roleplay_agent import roleplay_node as roleplay_v1

        return roleplay_v1(state)

    scenario_topic = state.get("scenario_topic", "일반 보이스피싱")
    messages = list(state.get("messages", []))
    turn_count = state.get("turn_count", 0)
    user_input = state.get("user_input", "")
    used = set(state.get("used_article_ids", []) or [])
    cases = state.get("rag_cases") or []

    # 첫 턴이거나 가디언 이후 새 시나리오면 다시 검색 (이미 쓴 기사는 제외)
    need_new = not cases or state.get("current_phase") == "guardian" or state.get("refresh_cases")
    if need_new:
        try:
            cases = retrieve_cases(scenario_topic, exclude=used)
        except Exception:  # 검색이 실패해도 롤플레이는 이어 가되, 조용히 넘어가지 않게 오류로 남긴다
            logger.exception("RAG v2 검색 실패 — 참고 사례 없이 진행 (topic=%s)", scenario_topic)
            cases = []
        used |= {c["id"] for c in cases}

    if user_input:
        messages.append(HumanMessage(content=user_input))
    short_term, new_summary = update_memory(messages=messages, turn_count=turn_count,
                                            existing_summary=state.get("long_term_summary", ""))
    stage_name, stage_guide = stage_for(turn_count)
    prompt = SYSTEM_PROMPT_V2.format(
        scenario_topic=scenario_topic, turn_count=turn_count, stage_name=stage_name, stage_guide=stage_guide,
        news_context=format_cases(cases), master_instruction=state.get("master_instruction", "롤플레이를 진행하세요."),
        conversation_context=build_context_for_llm(short_term, new_summary) or "(대화 시작 전)",
        request_rule=REQUEST_RULE_ALLOW if ALLOW_REQUEST else REQUEST_RULE_FORBID,
    )
    trigger = HumanMessage(content=user_input or ("시나리오를 시작해주세요." if turn_count == 0 else "대화를 계속해주세요."))
    try:
        response = get_roleplay_llm().invoke([SystemMessage(content=prompt), trigger])
        text = clean_output(response.content)
        meta = getattr(response, "response_metadata", {}) or {}
    except Exception as e:
        logger.error("Roleplay v2 LLM 호출 실패: %s", e)
        text, meta = ("네, 잠시만요… 확인해 보겠습니다." if user_input else "안녕하세요, 잠시 통화 가능하실까요?"), {}

    new_messages = ([HumanMessage(content=user_input)] if user_input else []) + [AIMessage(content=text)]
    return {
        "messages": new_messages,
        "turn_count": turn_count + 1,
        "current_phase": "roleplay",
        "user_input": "",
        "long_term_summary": new_summary,
        "scenario_context": format_cases(cases),
        "rag_cases": cases,
        "used_article_ids": sorted(used),
        "refresh_cases": False,
        "llm_meta": {k: meta.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration") if k in meta},
    }
