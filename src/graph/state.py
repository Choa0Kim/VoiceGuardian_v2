# VoiceGuardian 공유 상태 정의
# 모든 에이전트가 공유하는 State 타입

from typing import TypedDict, Literal, Annotated, Any
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage


class EvaluationResult(TypedDict):
    """Evaluator Agent의 평가 결과"""
    is_danger: bool           # 위험 여부 (개인정보 노출 등)
    is_refusal: bool          # 사용자가 완곡한 거절을 했는지 여부
    reason: str               # 판단 이유
    detected_info: list[str]  # 감지된 민감 정보 목록


class VoiceGuardianState(TypedDict):
    """
    VoiceGuardian 멀티 에이전트 시스템의 공유 상태
    
    Attributes:
        messages: 대화 이력 (LangGraph add_messages reducer 사용)
        current_phase: 현재 진행 단계
        evaluation_result: Evaluator Agent의 평가 결과
        scenario_topic: 현재 시나리오 주제 (예: "카드사 정보 유출", "정부 지원금")
        turn_count: 현재 대화 턴 수
        user_input: 사용자의 최신 입력
        master_instruction: Master Agent가 하위 에이전트에게 내리는 지시
        long_term_summary: 장기 메모리 (10턴 이상 대화 요약)
        refusal_count: 사용자의 완곡한 거절 횟수 (2회 이상이면 종료)
        scenario_context: RAG로 확보한 시나리오 컨텍스트(문장/요약)
        scenario_type: 시나리오 유형 ("phishing" 또는 "legitimate")
        legitimate_result: 정상 시나리오 종료 사유 ("natural_end" | "false_refusal" | "")
    """
    messages: Annotated[list[BaseMessage], add_messages]
    current_phase: Literal["init", "topic_selection", "roleplay", "evaluate", "guardian", "end"]
    evaluation_result: EvaluationResult | None
    scenario_topic: str
    turn_count: int
    user_input: str
    master_instruction: str
    long_term_summary: str
    refusal_count: int
    scenario_context: str
    scenario_type: Literal["phishing", "legitimate"]
    legitimate_result: str
    # [개인 리팩토링 2026.12] RAG v2 롤플레이용
    rag_cases: list[dict]          # 이번 시나리오에서 롤플레이가 참고하는 기사 문단
    used_article_ids: list[str]    # 이미 쓴 기사 id (가디언 이후 새 시나리오에서 제외)
    refresh_cases: bool            # True면 다음 롤플레이 턴에서 다시 검색
    llm_meta: dict                 # 마지막 LLM 호출의 토큰 · 시간 정보 (성능 측정용)


def validate_state(state: dict) -> VoiceGuardianState:
    """상태 필드 역할/타입 검증 및 기본값 보정"""
    defaults: VoiceGuardianState = {
        "messages": [],
        "current_phase": "init",
        "evaluation_result": None,
        "scenario_topic": "",
        "turn_count": 0,
        "user_input": "",
        "master_instruction": "",
        "long_term_summary": "",
        "refusal_count": 0,
        "scenario_context": "",
        "scenario_type": "phishing",
        "legitimate_result": "",
    }

    merged: dict[str, Any] = {**defaults, **state}

    if merged["current_phase"] not in {"init", "topic_selection", "roleplay", "evaluate", "guardian", "end"}:
        raise ValueError(f"current_phase가 유효하지 않습니다: {merged['current_phase']}")
    if not isinstance(merged["messages"], list):
        raise ValueError("messages는 list 타입이어야 합니다.")
    if not isinstance(merged["turn_count"], int):
        raise ValueError("turn_count는 int 타입이어야 합니다.")
    if not isinstance(merged["scenario_topic"], str):
        raise ValueError("scenario_topic은 str 타입이어야 합니다.")
    if not isinstance(merged["refusal_count"], int):
        raise ValueError("refusal_count는 int 타입이어야 합니다.")
    if not isinstance(merged["scenario_context"], str):
        raise ValueError("scenario_context는 str 타입이어야 합니다.")
    if merged["scenario_type"] not in {"phishing", "legitimate"}:
        raise ValueError(f"scenario_type이 유효하지 않습니다: {merged['scenario_type']}")
    if not isinstance(merged["legitimate_result"], str):
        raise ValueError("legitimate_result는 str 타입이어야 합니다.")


    return merged  # type: ignore[return-value]
