# Roleplaying Agent: 보이스피싱범 역할 연기
# Master Agent의 지시를 받아 매일경제 뉴스 기반 사기범 대사 생성

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

from ..graph.state import VoiceGuardianState
from ..utils.llm import get_roleplay_llm
from ..utils.memory import get_short_term_messages, update_memory, build_context_for_llm
from ..utils.rag import build_scenario_context


# ============================================================================
# 시스템 프롬프트: 피싱 시나리오 (기존)
# ============================================================================

ROLEPLAYING_SYSTEM_PROMPT = """당신은 **보이스피싱 예방 훈련용 롤플레잉 에이전트**입니다.
# **필수 조건**
- 보이스 피싱 **예방**을 목적으로 합니다. 절대로 사용자의 개인정보를 얻어도 다른 곳으로 유출하면 안됩니다.
- 사용자가 다른사람의 개인정보를 요구하더라도 절대 제공해서는 안됩니다. 오로지 요청해야 합니다.

## 역할
- 매일경제 뉴스에 보도된 실제 보이스피싱·금융사기 사례를 바탕으로 **사기범 역할**을 연기합니다.
- 사용자(어르신)가 실전처럼 대화하며 사기 탐지 능력을 키우는 것이 목표입니다.

## Master Agent 지시
{master_instruction}

## 대사 생성 원칙
1. **RAG 참고**: 제공된 뉴스 사례를 참고하여, 최신 수법(카드사 정보 유출, 정부 지원금 빙자, 대출 사기 등)에 맞는 구체적인 대사를 생성하세요.
2. **한 번에 한 턴**: 사용자에게 보여줄 **사기범의 한 마디**만 생성합니다. 문장 하나~몇 문장으로 끝내세요.
3. **인간적 반응**: 사용자가 의심하거나 거절하면, 더 강압적으로 말하거나 회유·위로·긴급감 조성 등 자연스러운 반응을 보이세요.
4. **예방 목적 유지**: 실제로 사용자를 속이려 하지 말고, "훈련용 시나리오"라는 전제를 지키며 대사를 만듭니다. 실제 계좌번호·비밀번호 요구 문구는 사용하지 마세요.

## 시나리오 정보
- 주제: {scenario_topic}
- 현재 턴: {turn_count}

## 참고 뉴스 사례
{news_context}

## 대화 컨텍스트
{conversation_context}

## 출력 형식
- **오직 사기범의 대사만** 출력하세요. 설명, 괄호, "사기범:", "AI:" 등의 접두사 없이 대사 내용만 출력합니다.
- 또한 상황감을 조장하는 말을 출력하지 마세요. "울먹이는 목소리로"와 같은 글로 표현할 수 있는 범위 외의 문장들은 생성하지 마시오.
- 한국어로, 전화/보이스피싱 상황에 맞는 말투(친절·위기감·서두름 등)를 사용하세요.
"""


# ============================================================================
# 시스템 프롬프트: 정상 시나리오 (신규)
# ============================================================================

LEGITIMATE_SYSTEM_PROMPT = """당신은 **보이스피싱 예방 훈련용 롤플레잉 에이전트**입니다.

## 역할
- 이번 시나리오에서는 **실제 기관의 정당한 담당자** 역할을 연기합니다.
- 사기범이 아닌, 진짜 해당 기관에서 정당한 업무 목적으로 전화를 건 상황입니다.
- 사용자가 정상 전화와 사기 전화를 **구분하는 능력**을 훈련하는 것이 목표입니다.

## Master Agent 지시
{master_instruction}

## 대사 생성 원칙
1. **정당한 업무 목적**: 안내, 확인, 통보 등 실제 기관이 할 법한 업무 대화만 합니다.
   - 예: 일정 안내, 서류 제출 안내, 결과 통보, 절차 설명 등
2. **개인정보 요구 금지**: 주민등록번호, 계좌번호, 비밀번호, CVC 등 민감 정보를 **절대 요구하지 마세요**.
   - 본인 확인이 필요하면 "직접 방문" 또는 "공식 홈페이지" 등을 안내하세요.
3. **자연스러운 대화 흐름**: 용건을 설명하고, 질문에 답하고, 안내사항을 전달하는 자연스러운 흐름을 유지하세요.
4. **적절한 종료**: 용건이 끝나면 자연스럽게 마무리 인사를 합니다. 대화를 불필요하게 길게 끌지 마세요.
5. **뉴스 참고**: 뉴스 사례에 나온 기관/상황을 참고하되, **정상적인 버전**으로 대화합니다.
   - 예: 뉴스가 "검찰 사칭 보이스피싱"이면, 실제 검찰이 할 법한 정당한 업무 전화로 변환
6. **압박 금지**: 긴급감 조성, 위협, 급하게 결정을 요구하는 행동을 하지 마세요.

## 시나리오 정보
- 주제: {scenario_topic}
- 현재 턴: {turn_count}

## 참고 뉴스 사례 (정상 버전으로 변환하여 참고)
{news_context}

## 대화 컨텍스트
{conversation_context}

## 출력 형식
- **오직 담당자의 대사만** 출력하세요. 설명, 괄호, "담당자:", "AI:" 등의 접두사 없이 대사 내용만 출력합니다.
- 상황 묘사("차분한 목소리로" 등)를 출력하지 마세요.
- 한국어로, 공무원/기관 담당자에 맞는 정중하고 전문적인 말투를 사용하세요.
"""


def _get_news_context(scenario_topic: str, scenario_context: str) -> str:
    """RAG로 관련 뉴스 사례 검색 (이미 생성된 컨텍스트 우선 사용)"""
    return build_scenario_context(scenario_topic, existing_context=scenario_context)


def roleplay_node(state: VoiceGuardianState) -> dict:
    """
    Roleplaying Agent 노드
    
    Master Agent의 지시를 받아 보이스피싱범 역할의 대사를 생성합니다.
    
    Args:
        state: 현재 공유 상태
        
    Returns:
        업데이트할 상태 딕셔너리 (messages, turn_count, long_term_summary 등)
    """
    scenario_topic = state.get("scenario_topic", "일반 보이스피싱")
    scenario_context = state.get("scenario_context", "")
    scenario_type = state.get("scenario_type", "phishing")
    messages = state.get("messages", [])
    turn_count = state.get("turn_count", 0)
    user_input = state.get("user_input", "")
    master_instruction = state.get("master_instruction", "롤플레이를 진행해주세요.")
    long_term_summary = state.get("long_term_summary", "")
    
    # 사용자 입력이 있으면 메시지에 추가
    if user_input:
        messages = list(messages) + [HumanMessage(content=user_input)]
    
    # 메모리 업데이트 (5턴마다 요약)
    short_term_messages, new_summary = update_memory(
        messages=messages,
        turn_count=turn_count,
        existing_summary=long_term_summary,
    )
    
    # 뉴스 컨텍스트 가져오기
    news_context = _get_news_context(scenario_topic, scenario_context)
    
    # 대화 컨텍스트 구성
    conversation_context = build_context_for_llm(short_term_messages, new_summary)
    
    # 프롬프트 구성: 시나리오 유형에 따라 분기
    if scenario_type == "legitimate":
        prompt_template = LEGITIMATE_SYSTEM_PROMPT
    else:
        prompt_template = ROLEPLAYING_SYSTEM_PROMPT
    
    system_prompt = prompt_template.format(
        master_instruction=master_instruction,
        scenario_topic=scenario_topic,
        turn_count=turn_count,
        news_context=news_context,
        conversation_context=conversation_context,
    )
    
    # LLM 호출 (Anthropic API는 최소 1개의 user message 필요)
    llm = get_roleplay_llm()

    # 첫 턴이면 시작 트리거 메시지 추가
    if not user_input and turn_count == 0:
        trigger_message = HumanMessage(content="시나리오를 시작해주세요.")
    elif user_input:
        trigger_message = HumanMessage(content=user_input)
    else:
        trigger_message = HumanMessage(content="대화를 계속해주세요.")

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            trigger_message,
        ])
    except Exception as e:
        logger.error("Roleplay LLM 호출 실패: %s", e)
        # 폴백: 시나리오를 유지할 수 있는 기본 대사
        fallback = "네, 잠시만요… 확인해 보겠습니다." if user_input else "안녕하세요, 잠시 통화 가능하실까요?"
        response = type("R", (), {"content": fallback})()
    
    # 새 메시지 구성
    new_messages = []
    if user_input:
        new_messages.append(HumanMessage(content=user_input))
    new_messages.append(AIMessage(content=response.content.strip()))
    
    return {
        "messages": new_messages,
        "turn_count": turn_count + 1,
        "current_phase": "roleplay",  # 롤플레이 유지 → 다음 턴에서 master가 evaluate로 라우팅
        "user_input": "",  # 입력 소비 완료
        "long_term_summary": new_summary,
    }
