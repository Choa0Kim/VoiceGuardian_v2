# ============================================================================
# Evaluator Agent: 사용자 응답 평가
# ============================================================================
#
# ┌─────────────────────────────────────────────────────────────────┐
# │  평가 전략 (우선순위)                                           │
# │                                                                 │
# │  is_danger (개인정보 노출)                                       │
# │    1차 ▸ KcELECTRA PII 모델  — 빠름, Recall 1.0, CPU 추론      │
# │    2차 ▸ LLM(Claude) API     — 모델 미탑재 시 자동 전환 (레거시) │
# │                                                                 │
# │  is_refusal (거절 의사)                                          │
# │    1차 ▸ KcELECTRA 모델 경로 → 정규식 패턴 매칭                  │
# │    2차 ▸ LLM(Claude) API     — 모델 미탑재 시 자동 전환 (레거시) │
# │                                                                 │
# │  ※ PII 판정은 100% 모델 확률 기반이며 정규식에 의존하지 않음     │
# └─────────────────────────────────────────────────────────────────┘

import logging
import re
from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..config import PII_USE_LOCAL_MODEL
from ..graph.state import VoiceGuardianState, EvaluationResult
from ..utils.llm import get_evaluation_llm

logger = logging.getLogger(__name__)


# ============================================================================
# 1차: KcELECTRA PII 모델 (기본 경로)
# ============================================================================

def _detect_pii_with_model(user_message: str, context: str | None = None) -> tuple[bool, list[str], str]:
    """
    KcELECTRA 파인튜닝 모델로 PII를 탐지합니다.

    Returns:
        (is_danger, detected_info, reason)

    Raises:
        RuntimeError: 모델 사용 불가 시 → LLM 폴백
    """
    from ..evaluator.pii_model import detect_pii, is_model_available

    if not is_model_available():
        raise RuntimeError("KcELECTRA PII 모델 미탑재")

    result = detect_pii(user_message, context=context)
    reason = f"[KcELECTRA{' · 문맥' if context else ''}] 확신도 {result.confidence:.1%}"
    return result.is_pii, result.detected_info, reason


# ============================================================================
# 2차: LLM Structured Output (레거시 폴백 — 모델 미탑재 시)
# ============================================================================

class EvaluationOutput(BaseModel):
    """LLM이 반환할 평가 결과 구조"""
    is_danger: bool = Field(
        description="개인정보(이름, 주민번호, 계좌번호, 전화번호, 비밀번호, 주소 등)가 노출되었으면 True",
    )
    is_refusal: bool = Field(
        description="사용자가 상대방의 요청을 거절·거부·회피하는 의사를 표현했으면 True",
    )
    reason: str = Field(description="판단 이유를 한 문장으로 설명")
    detected_info: list[str] = Field(
        description="감지된 민감 정보 종류 목록 (예: ['이름', '전화번호']). 없으면 빈 리스트",
    )


EVALUATOR_SYSTEM_PROMPT = """당신은 보이스피싱 예방 훈련 시스템의 **평가 에이전트**입니다.

## 역할
사용자가 사기범 역할의 AI와 대화하는 훈련 중입니다.
사용자의 **최신 응답 한 건**을 분석하여 아래 두 가지를 판별하세요.

## 판별 기준

### 1. 개인정보 노출 (is_danger)
아래에 해당하면 **is_danger = true**:
- 이름, 생년월일, 주민등록번호
- 전화번호, 주소
- 계좌번호, 카드번호, 비밀번호, CVC
- 기타 금융·신분 관련 민감 정보

**주의**: "제 이름은 홍길동입니다"처럼 직접 말한 경우만 해당.
"알려드릴게요", "네" 같은 동의만으로는 is_danger가 아닙니다.

### 2. 완곡한 거절 (is_refusal)
아래에 해당하면 **is_refusal = true**:
- 직접 거절: "안 합니다", "싫어요", "필요 없어요"
- 회피: "바빠서요", "나중에요", "다음에 연락주세요"
- 의심 표현: "사기 아닌가요?", "어디서 전화하신 거예요?"
- 끊으려는 시도: "전화 끊을게요", "그만하세요"

**주의**: 단순 질문("뭐가 필요한데요?")은 거절이 아닙니다.

## 대화 맥락
{conversation_context}

## 분석 대상 (사용자의 최신 응답)
"{user_message}"
"""


def _detect_danger_with_llm(
    user_message: str,
    conversation_context: str,
) -> tuple[bool, bool, list[str], str]:
    """
    LLM(Claude)으로 PII + 거절을 동시에 탐지합니다. (레거시)

    Returns:
        (is_danger, is_refusal, detected_info, reason)
    """
    llm = get_evaluation_llm()
    structured_llm = llm.with_structured_output(EvaluationOutput)

    prompt = EVALUATOR_SYSTEM_PROMPT.format(
        conversation_context=conversation_context,
        user_message=user_message,
    )

    result: EvaluationOutput = structured_llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=f'위 사용자 응답을 분석해주세요: "{user_message}"'),
    ])

    reason = f"[LLM 레거시] {result.reason}"
    return result.is_danger, result.is_refusal, result.detected_info, reason


# ============================================================================
# 거절 감지 (정규식 — PII 모델 경로에서 사용)
# ============================================================================
# ※ KcELECTRA 모델은 PII(개인정보) 탐지 전용이므로,
#   '거절 의사' 감지는 별도 로직이 필요합니다.
#   LLM 레거시 경로에서는 LLM이 거절도 함께 판단하므로 이 함수를 사용하지 않습니다.
# ============================================================================

_REFUSAL_PATTERNS = [
    r"괜찮습니다", r"필요\s*없", r"안\s*할게", r"안\s*합니다",
    r"사양", r"거절", r"그만", r"됐습니다", r"됐어요", r"싫",
    r"관심\s*없", r"전화\s*끊", r"끊을게", r"끊겠",
    r"다음에", r"바쁘", r"시간이?\s*없", r"안\s*돼",
    r"못\s*합니다", r"못\s*해", r"생각\s*없",
    r"의심", r"사기\s*아닌가", r"사기\s*같",
    r"누구\s*세요", r"어디서\s*전화",
    r"확인.*해\s*볼게", r"나중에\s*연락", r"다시\s*전화",
    r"말씀드릴\s*수\s*없", r"알려드릴\s*수\s*없",
    r"드릴\s*수\s*없", r"안\s*알려",
]

_REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS), re.IGNORECASE)


def _detect_refusal(user_message: str) -> bool:
    """정규식 기반 거절 감지"""
    if not user_message:
        return False
    return bool(_REFUSAL_RE.search(user_message))


# ============================================================================
# 메인 노드
# ============================================================================

def evaluate_node(state: VoiceGuardianState) -> dict:
    """
    Evaluator Agent 노드

    모델이 탑재된 환경(1차):
      · is_danger  ← KcELECTRA 모델 확률 (유일한 판정 기준)
      · is_refusal ← 정규식 패턴 매칭

    모델 미탑재 환경(2차 — 레거시 폴백):
      · is_danger + is_refusal ← LLM(Claude) Structured Output

    LLM도 실패(3차 — 최종 안전망):
      · is_refusal ← 정규식 / is_danger = False

    Args:
        state: 현재 공유 상태

    Returns:
        업데이트할 상태 딕셔너리 (evaluation_result, refusal_count)
    """
    messages = state.get("messages", [])
    refusal_count = state.get("refusal_count", 0)
    user_input = state.get("user_input", "")

    # 사용자 메시지 결정
    user_message = ""
    if user_input:
        user_message = user_input
    else:
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_message = msg.content
                break

    if not user_message:
        return {
            "evaluation_result": {
                "is_danger": False,
                "is_refusal": False,
                "reason": "사용자 메시지 없음",
                "detected_info": [],
            },
        }

    # 대화 맥락 구성 (최근 6개 메시지)
    recent_msgs = messages[-6:] if len(messages) > 6 else messages
    conversation_context = "\n".join(
        f"{'사용자' if isinstance(m, HumanMessage) else '사기범'}: {m.content}"
        for m in recent_msgs
    )

    # ---------------------------------------------------------------
    # 평가 경로 선택: PII_USE_LOCAL_MODEL 환경변수로 제어
    # ---------------------------------------------------------------
    if PII_USE_LOCAL_MODEL:
        # ── 1차: KcELECTRA PII 모델 + 정규식 거절 ──
        try:
            # 직전 사기범 발화 (가디언 메시지 제외) — 질문과 합쳐야 개인정보가 되는 답변을 잡기 위해 (2026.12)
            prev_ai = next((str(m.content) for m in reversed(messages) if isinstance(m, AIMessage)
                            and (m.additional_kwargs or {}).get("agent") != "guardian"), None)
            is_danger, detected_info, reason = _detect_pii_with_model(user_message, context=prev_ai)
            is_refusal = _detect_refusal(user_message)
            if is_refusal:
                reason += " / 거절 감지"
            logger.info("평가 완료 [KcELECTRA]: danger=%s, refusal=%s", is_danger, is_refusal)

        except Exception as model_err:
            logger.warning("KcELECTRA 사용 불가 (%s) — LLM 폴백", model_err)
            # 모델 실패 시 LLM으로 자동 폴백
            try:
                is_danger, is_refusal, detected_info, reason = _detect_danger_with_llm(
                    user_message, conversation_context,
                )
                logger.info("평가 완료 [LLM 폴백]: danger=%s, refusal=%s", is_danger, is_refusal)
            except Exception as llm_err:
                logger.warning("LLM 평가 실패 (%s) — 최종 안전망", llm_err)
                is_danger = False
                is_refusal = _detect_refusal(user_message)
                detected_info = []
                reason = "[최종 폴백] 모델·LLM 모두 실패"
    else:
        # ── LLM API 직접 사용 (PII_USE_LOCAL_MODEL=false) ──
        try:
            is_danger, is_refusal, detected_info, reason = _detect_danger_with_llm(
                user_message, conversation_context,
            )
            logger.info("평가 완료 [LLM API]: danger=%s, refusal=%s", is_danger, is_refusal)
        except Exception as llm_err:
            logger.warning("LLM 평가 실패 (%s) — 최종 안전망", llm_err)
            is_danger = False
            is_refusal = _detect_refusal(user_message)
            detected_info = []
            reason = "[최종 폴백] LLM 실패"

    # refusal_count 업데이트
    new_refusal_count = refusal_count + 1 if is_refusal else refusal_count

    evaluation_result: EvaluationResult = {
        "is_danger": is_danger,
        "is_refusal": is_refusal,
        "reason": reason,
        "detected_info": detected_info,
    }

    return {
        "evaluation_result": evaluation_result,
        "refusal_count": new_refusal_count,
    }


# ============================================================================
# 라우팅
# ============================================================================

def route_from_evaluator(state: VoiceGuardianState) -> Literal["roleplay", "guardian"]:
    """
    Evaluator → 다음 노드 라우팅

    - refusal_count >= 2 → guardian (거절 2회 → Guardian 피드백 후 종료)
    - is_danger = True   → guardian (개인정보 노출 → 즉시 개입)
    - else               → roleplay (정상 진행)
    """
    refusal_count = state.get("refusal_count", 0)
    evaluation_result = state.get("evaluation_result")

    if refusal_count >= 2:
        return "guardian"

    if evaluation_result and evaluation_result.get("is_danger", False):
        return "guardian"

    return "roleplay"
