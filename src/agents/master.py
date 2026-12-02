# Master Agent: 대화 흐름 총괄 및 하위 에이전트 지시
# LLM을 사용하여 상황 분석 및 자연어 지시 생성
#
# ============================================================================
# LangGraph 노드 vs 엣지 개념 설명
# ============================================================================
#
# [노드 (Node)] - master_node 함수
#   - 상태(state)를 받아서 업데이트된 상태를 반환
#   - 실제 작업 수행 (LLM 호출, 데이터 처리 등)
#   - 반환값이 기존 state에 merge됨
#
# [엣지 (Edge)] - route_from_master 함수  
#   - 상태(state)를 읽고 다음 노드 이름을 반환
#   - 상태를 수정하지 않음 (읽기 전용)
#   - 그래프의 흐름을 결정하는 라우팅 역할
#
# 실행 순서: 노드 실행 → 엣지로 다음 노드 결정 → 다음 노드 실행 → ...
# ============================================================================

import logging
import random
from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..config import MAX_TURNS_PHISHING, MAX_TURNS_LEGITIMATE, LEGITIMATE_SCENARIO_PROB
from ..graph.state import VoiceGuardianState
from ..utils.llm import get_master_llm
from ..utils.memory import build_context_for_llm, get_short_term_messages
from ..utils.rag import build_scenario_context

logger = logging.getLogger(__name__)


# Master Agent 시스템 프롬프트
MASTER_SYSTEM_PROMPT = """당신은 보이스피싱 예방 훈련 시스템의 **Master Agent**입니다.

## 역할
- 전체 훈련 흐름을 관리하고, 하위 에이전트(Roleplay, Evaluator, Guardian)에게 지시를 내립니다.
- 직접 사용자와 대화하지 않고, 하위 에이전트를 통해 소통합니다.
- 단, 시나리오 주제 선택 시에만 사용자에게 직접 질문합니다.

## 현재 상태
- 진행 단계: {current_phase}
- 시나리오 주제: {scenario_topic}
- 현재 턴: {turn_count}

## 대화 컨텍스트
{conversation_context}

## 작업
{task_description}

## 출력 형식
지시 내용만 간결하게 출력하세요. 설명이나 접두사 없이 지시문만 작성합니다.
"""


# 작업별 설명
TASK_DESCRIPTIONS = {
    "topic_selection": """사용자에게 훈련하고 싶은 보이스피싱 시나리오 유형을 물어보세요.
친절하고 자연스럽게 질문하세요. 예시 유형도 몇 가지 제시해주세요.
(예: 카드사 사칭, 정부기관 사칭, 대출 사기, 택배 사칭 등)""",
    
    "parse_topic": """사용자의 응답에서 원하는 시나리오 유형을 파악하세요.
파악한 시나리오 주제만 간결하게 출력하세요. (예: "검찰 사칭", "카드사 정보 유출")
만약 명확하지 않으면 "일반 보이스피싱"으로 설정하세요.""",
    
    "start_roleplay": """Roleplay Agent에게 시나리오 시작을 지시하세요.
뉴스 데이터를 참고하여 {scenario_topic} 시나리오로 롤플레이를 시작하라고 지시하세요.""",
    
    "continue_roleplay": """Roleplay Agent에게 대화 계속을 지시하세요.
사용자의 응답을 고려하여 자연스럽게 대화를 이어가라고 지시하세요.
사용자가 의심하면 더 설득력 있게, 거절하면 다른 방식으로 접근하라고 지시하세요.""",
    
    "after_guardian": """Guardian Agent의 교육이 끝났습니다.
같은 주제({scenario_topic})이지만 **다른 세부 상황**으로 새 시나리오를 시작하라고 지시하세요.
예: 이전에 '카드 정지' 명목이었다면, 이번엔 '수사 협조 요청' 등 다른 접근법을 사용하세요.
새로운 뉴스 사례를 참고하여 이전과 다른 수법으로 롤플레이를 시작하라고 지시하세요.""",

    "start_legitimate": """Roleplay Agent에게 정상 시나리오 시작을 지시하세요.
{scenario_topic} 주제로, 실제 해당 기관의 담당자가 정당한 업무 목적으로 전화를 건 상황을 롤플레이하라고 지시하세요.
개인정보를 요구하지 않는 자연스러운 업무 대화를 진행하라고 지시하세요.
예: 안내 사항 전달, 일정 확인, 서류 제출 안내 등 실제 기관이 할 법한 업무 전화입니다.""",

    "continue_legitimate": """Roleplay Agent에게 정상 대화를 계속하라고 지시하세요.
사용자의 응답에 맞게 자연스럽게 업무 대화를 이어가라고 지시하세요.
개인정보를 요구하지 말고, 용건에 맞는 자연스러운 대화를 이어가세요.""",
}


def master_node(state: VoiceGuardianState) -> dict:
    """
    Master Agent 노드 (Node)
    
    현재 상태를 분석하여:
    1. 다음 단계를 결정
    2. 하위 에이전트에게 전달할 지시를 LLM으로 생성
    
    Args:
        state: 현재 공유 상태
        
    Returns:
        업데이트할 상태 딕셔너리
    """
    current_phase = state.get("current_phase", "init")
    scenario_topic = state.get("scenario_topic", "")
    turn_count = state.get("turn_count", 0)
    user_input = state.get("user_input", "")
    messages = state.get("messages", [])
    long_term_summary = state.get("long_term_summary", "")
    scenario_context = state.get("scenario_context", "")
    
    logger.debug(
        "Master 진입: phase=%s, turn=%d, scenario_type=%s, user_input=%s",
        current_phase, turn_count, state.get("scenario_type", "?"), bool(user_input),
    )

    # 대화 컨텍스트 구성
    short_term = get_short_term_messages(messages)
    conversation_context = build_context_for_llm(short_term, long_term_summary)
    
    # ========================================
    # 단계별 처리
    # ========================================
    
    # 1. 초기 상태: 시나리오 주제 확인
    if current_phase == "init":
        if scenario_topic:
            # 주제가 이미 있음 (CLI로 전달됨) → 롤플레이 시작
            rag_context = _build_scenario_context(scenario_topic)
            scenario_type = _decide_scenario_type()
            task_key = "start_legitimate" if scenario_type == "legitimate" else "start_roleplay"
            result = _generate_instruction(
                state, task_key,
                next_phase="roleplay",
                conversation_context=conversation_context,
                rag_context=rag_context,
            )
            result["scenario_type"] = scenario_type
            result["legitimate_result"] = ""
            return result
        else:
            # 주제 없음 → 사용자에게 질문
            question = _generate_instruction(
                state, "topic_selection",
                next_phase="topic_selection",
                conversation_context=conversation_context,
            )
            return {
                **question,
                "messages": [AIMessage(content=question.get("master_instruction", ""))],
            }
    
    # 2. 주제 선택 단계: 사용자 응답 파싱
    if current_phase == "topic_selection" and user_input:
        # 사용자 응답에서 주제 추출
        parsed_topic = _parse_topic_from_input(user_input, conversation_context)
        rag_context = _build_scenario_context(parsed_topic)
        scenario_type = _decide_scenario_type()
        
        if scenario_type == "legitimate":
            instruction = (
                f"뉴스 데이터를 참고하여 '{parsed_topic}' 주제로 "
                f"실제 해당 기관의 정당한 업무 전화 시나리오를 시작해. "
                f"담당자 역할로 첫 대사를 생성해."
            )
        else:
            instruction = (
                f"뉴스 데이터를 참고하여 '{parsed_topic}' 시나리오로 "
                f"보이스피싱 롤플레이를 시작해. 사기범 역할로 첫 대사를 생성해."
            )
        
        return {
            "scenario_topic": parsed_topic,
            "current_phase": "roleplay",
            "master_instruction": instruction,
            "user_input": "",  # 입력 소비
            "scenario_context": rag_context,
            "scenario_type": scenario_type,
            "legitimate_result": "",
        }
    
    # 3. Guardian 후 복귀 → 같은 사례, 다른 접근법으로 시나리오 재개
    if current_phase == "guardian":
        result = _generate_instruction(
            state, "after_guardian",
            next_phase="roleplay",
            conversation_context=conversation_context,
        )
        # [개인 리팩토링 2026.12] '새로운 뉴스 사례'를 지시만 하고 검색은 다시 하지 않던 문제 수정:
        # 롤플레이 v2가 이미 쓴 기사를 빼고 다시 검색하도록 표시한다.
        result["refresh_cases"] = True
        return result
    
    # 4. 롤플레이 진행 중: 사용자 응답 처리
    if current_phase == "roleplay" and user_input:
        scenario_type = state.get("scenario_type", "phishing")
        logger.debug("Master 사용자 응답: scenario_type=%s, input='%s'", scenario_type, user_input[:50])

        if scenario_type == "phishing":
            # 피싱 시나리오: 기존 로직 — evaluator로 이동
            return {
                "current_phase": "evaluate",
                "master_instruction": "사용자의 응답을 평가해. 개인정보 노출 여부를 확인해.",
            }
        else:
            # 정상 시나리오: master가 직접 대화 완료/거절 여부 판단
            is_done, is_false_refusal = _analyze_legitimate_conversation(
                user_input, conversation_context
            )
            if is_false_refusal:
                return {
                    "current_phase": "guardian",
                    "legitimate_result": "false_refusal",
                    "master_instruction": "사용자가 정상적인 전화를 사기로 의심하거나 거절했습니다. 피드백을 제공해주세요.",
                }
            elif is_done:
                return {
                    "current_phase": "guardian",
                    "legitimate_result": "natural_end",
                    "master_instruction": "정상 시나리오가 자연스럽게 종료되었습니다. 피드백을 제공해주세요.",
                }
            else:
                # 대화 계속
                return _generate_instruction(
                    state, "continue_legitimate",
                    next_phase="roleplay",
                    conversation_context=conversation_context,
                    rag_context=scenario_context,
                )
    
    # 5. 평가 후 롤플레이 계속
    if current_phase == "evaluate":
        return _generate_instruction(
            state, "continue_roleplay",
            next_phase="roleplay",
            conversation_context=conversation_context,
            rag_context=scenario_context,
        )
    
    # 기본: 현재 상태 유지
    return {}


def _generate_instruction(
    state: VoiceGuardianState,
    task_key: str,
    next_phase: str,
    conversation_context: str,
    rag_context: str | None = None,
) -> dict:
    """LLM을 사용하여 하위 에이전트 지시 생성"""
    scenario_topic = state.get("scenario_topic", "")
    turn_count = state.get("turn_count", 0)
    current_phase = state.get("current_phase", "init")
    
    task_description = TASK_DESCRIPTIONS.get(task_key, "")
    if "{scenario_topic}" in task_description:
        task_description = task_description.format(scenario_topic=scenario_topic or "보이스피싱")
    
    prompt = MASTER_SYSTEM_PROMPT.format(
        current_phase=current_phase,
        scenario_topic=scenario_topic or "(미선택)",
        turn_count=turn_count,
        conversation_context=conversation_context or "(대화 시작)",
        task_description=task_description,
    )
    
    try:
        llm = get_master_llm()
        response = llm.invoke(prompt)
        instruction = response.content.strip()
    except Exception as e:
        # LLM 실패 시 기본 지시
        instruction = f"[기본 지시] {task_key} 단계를 진행해주세요."
    
    result = {
        "current_phase": next_phase,
        "master_instruction": instruction,
    }
    if rag_context is not None:
        result["scenario_context"] = rag_context
    return result


# ============================================================================
# 시나리오 유형 결정 및 정상 시나리오 분석
# ============================================================================

def _decide_scenario_type() -> str:
    """
    시나리오 유형을 확률적으로 결정합니다.
    확률은 config.LEGITIMATE_SCENARIO_PROB으로 제어합니다. (기본 ~30%)
    """
    return "legitimate" if random.random() < LEGITIMATE_SCENARIO_PROB else "phishing"


class LegitimateAnalysisOutput(BaseModel):
    """정상 시나리오 대화 분석 결과"""
    is_conversation_done: bool = Field(
        description="정상적인 업무 대화가 자연스럽게 끝났는지 여부 (용건 전달 완료, 마무리 인사 등)"
    )
    is_false_refusal: bool = Field(
        description="사용자가 정상 전화를 사기로 의심하거나 거절/회피하는 의사를 표현했는지 여부"
    )


_LEGITIMATE_ANALYSIS_PROMPT = """당신은 보이스피싱 예방 훈련 시스템의 분석 에이전트입니다.

현재 **정상적인 기관 업무 전화** 시나리오가 진행 중입니다.
(사기 전화가 아닌, 실제 기관 담당자와의 정당한 업무 대화입니다.)

## 대화 맥락
{conversation_context}

## 사용자의 최신 응답
"{user_input}"

## 분석 기준

### 1. 대화 자연 종료 (is_conversation_done)
아래에 해당하면 True:
- 담당자가 용건을 모두 전달하고, 사용자가 이해/확인했음
- 마무리 인사를 나눔 ("감사합니다", "알겠습니다", "좋은 하루 되세요" 등)
- 더 이상 전달할 내용이 없는 상태

### 2. 오인 거절 (is_false_refusal)
아래에 해당하면 True:
- 사용자가 정상 전화를 사기로 의심: "사기 아닌가요?", "어디서 전화하신 거예요?"
- 거절/회피: "필요 없어요", "전화 끊을게요", "다음에 연락주세요"
- 끊으려는 시도: "그만하세요", "관심 없어요"

**주의**: 단순 질문("무슨 일이세요?", "어떤 건인가요?")은 거절이 아닙니다."""


def _analyze_legitimate_conversation(
    user_input: str, conversation_context: str
) -> tuple[bool, bool]:
    """
    정상 시나리오에서 사용자 응답을 분석합니다.
    
    Returns:
        (is_conversation_done, is_false_refusal) 튜플
    """
    prompt = _LEGITIMATE_ANALYSIS_PROMPT.format(
        conversation_context=conversation_context or "(대화 시작)",
        user_input=user_input,
    )
    
    try:
        llm = get_master_llm()
        structured_llm = llm.with_structured_output(LegitimateAnalysisOutput)
        result: LegitimateAnalysisOutput = structured_llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=f"위 사용자 응답을 분석해주세요: \"{user_input}\""),
        ])
        return (result.is_conversation_done, result.is_false_refusal)
    except Exception as e:
        logger.warning("정상 시나리오 분석 LLM 실패 — 대화 계속: %s", e)
        return (False, False)


def _build_scenario_context(scenario_topic: str) -> str:
    """RAG에서 시나리오 관련 사례를 검색하고 컨텍스트 텍스트를 생성"""
    return build_scenario_context(scenario_topic)


def _parse_topic_from_input(user_input: str, conversation_context: str) -> str:
    """사용자 입력에서 시나리오 주제 추출"""
    prompt = f"""사용자가 보이스피싱 훈련에서 원하는 시나리오 유형을 말했습니다.

사용자 입력: "{user_input}"

이 입력에서 시나리오 주제를 추출하세요.
예시: "검찰 사칭", "카드사 정보 유출", "대출 사기", "정부 지원금 사기" 등
명확하지 않으면 "일반 보이스피싱"으로 설정하세요.

주제만 간결하게 출력하세요:"""
    
    try:
        llm = get_master_llm()
        response = llm.invoke(prompt)
        return response.content.strip()
    except Exception as e:
        logger.warning("주제 파싱 LLM 실패 — 기본값 사용: %s", e)
        return "일반 보이스피싱"


def route_from_master(state: VoiceGuardianState) -> Literal["roleplay", "evaluate", "guardian", "human_input", "__end__"]:
    """
    Master에서 다음 노드로 라우팅 (Edge)
    
    ※ 이 함수는 상태를 수정하지 않고, 다음 노드 이름만 반환합니다.
    
    - topic_selection → human_input (interrupt로 사용자 입력 대기)
    - roleplay → roleplay 노드
    - evaluate → evaluate 노드
    - guardian → guardian 노드
    - refusal >= 2 → __end__ (세션 종료)
    - max turns → guardian (취약점 경고 후 종료)
    """
    current_phase = state.get("current_phase", "init")
    turn_count = state.get("turn_count", 0)
    refusal_count = state.get("refusal_count", 0)
    scenario_type = state.get("scenario_type", "phishing")
    
    # 피싱 시나리오 전용 종료 조건
    if scenario_type == "phishing":
        # 완곡한 거절 2회 이상 → 종료
        if refusal_count >= 2:
            return "__end__"
        
        # 최대 턴 수 도달 → Guardian이 취약점 경고 후 종료
        if turn_count >= MAX_TURNS_PHISHING:
            return "guardian"
    else:
        # 정상 시나리오: 최대 턴 도달 시 자연 종료로 Guardian 이동
        if turn_count >= MAX_TURNS_LEGITIMATE:
            return "guardian"
    
    # 현재 phase에 따라 라우팅
    if current_phase == "topic_selection":
        return "human_input"  # interrupt로 사용자 입력 대기
    elif current_phase == "roleplay":
        return "roleplay"
    elif current_phase == "evaluate":
        return "evaluate"
    elif current_phase == "guardian":
        return "guardian"

    # 기본: 롤플레이
    return "roleplay"
