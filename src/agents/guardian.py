# Guardian Agent: 위험 상황 개입 및 교육 / 훈련 종료 피드백
# 개인정보 노출 시 경고, 거절 2회 달성 시 칭찬 피드백 제공
# 최대 턴 도달 + 거절 부족 시 강력 취약점 경고
import re
import logging
from typing import Literal
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..config import MAX_TURNS_PHISHING
from ..graph.state import VoiceGuardianState
from ..utils.llm import get_guardian_llm
from ..tools.voice_phishing_rag import search_voice_phishing_cases, format_rag_result_for_llm

logger = logging.getLogger(__name__)


GUARDIAN_SYSTEM_PROMPT = """당신은 보이스피싱 예방 훈련 시스템의 **가디언 에이전트**입니다.

## 역할
사용자가 사기범 역할의 AI와 대화하는 **훈련**을 진행했습니다.
지금 사용자에게 **교육 메시지**를 전달해야 합니다.

## 현재 상황
- 시나리오: {scenario_topic}
- 대화 턴: {turn_count}
- 거절 횟수: {refusal_count}
- 개입 사유: {intervention_reason}

## 대화 내역
{conversation_context}

## 참고 뉴스 사례
{news_context}

## ⚠️ 중요 출력 규칙 (반드시 준수)
1. **절대 URL을 스스로 생성하지 마세요.**
2. [기사 1]의 사례를 언급했다면, 해당 문장이나 문단이 끝나는 지점에 반드시 `[LINK_1]` 태그를 붙이세요.
3. [기사 2]의 사례를 언급했다면, 해당 지점에 반드시 `[LINK_2]` 태그를 붙이세요.

## 상황별 지침
- {output_instruction}
- 절대 URL을 직접 생성하지 마세요. 뉴스 사례 언급 시 기사 내용은 인용하되, 링크는 반드시 [__NEWS_LINKS_PLACEHOLDER__] 위치에 삽입될 것입니다.

## 출력 형식
- 친절하고 교육적인 톤으로 작성하세요.
- 한국어로 작성하세요.
- **'text'**와 같이 '' 혹은 ""같은 특수기호와 그 사이에 있는 문자는 강조하지 마시오(해당 조건이면 *을 쓰지 마지오).

"""

# 개입 사유별 출력 지침
_INSTRUCTION_DANGER = """사용자가 대화에 자신의 개인정보를 노출했습니다.
1. 노출된 정보(이름, 번호 등)를 지적하고 왜 위험한지 뉴스 사례를 인용해 설명하세요.
2. 왜 위험한지 뉴스 사례를 인용하여 설명하세요.
3. 설명 직후 반드시 관련 기사 태그(`[LINK_1]` 등)를 붙이세요.
4. 올바른 대처법을 안내하고 훈련을 계속하도록 유도하세요.
5. "다른 상황도 연습해볼까요?" 등으로 학습 지속을 유도하세요."""

_INSTRUCTION_REFUSAL_COMPLETE = """사용자가 사기범의 요구를 2회 거절하여 훈련이 종료됩니다.
1. 대응을 칭찬하고 이 시나리오의 사기 패턴을 분석하세요.
2. 이 시나리오가 어떤 유형의 사기 패턴이었는지 설명하세요.
3. 뉴스 사례를 인용하여 실제 피해 사례와 연결지어 주세요.
4. 실제 유사 피해 사례 뉴스를 인용하여 경각심을 주되, 인용 직후 반드시 태그(`[LINK_1]` 등)를 붙이세요.
5. 실생활에서 활용할 핵심 대응 팁을 2-3개 알려주세요.
6. 훈련 종료 인사를 하세요. 종료 인사는 짧게 한문장으로 요약해서 작성하세요."""

# ============================================================================
# 정상 시나리오용 피드백 템플릿
# ============================================================================

_INSTRUCTION_LEGITIMATE_COMPLETE = """정상적인 전화 시나리오가 자연스럽게 종료되었습니다.

1. 이 시나리오가 **실제 정당한 업무 전화**였음을 명확히 알려주세요.
2. 사용자가 적절히 대응했다고 칭찬하세요.
3. 정상 전화와 보이스피싱을 구분하는 핵심 포인트를 설명하세요:
   - 정상 전화의 특징: 개인정보를 요구하지 않음, 공식 절차를 안내함, 급하게 재촉하지 않음
   - 사기 전화의 특징: 개인정보(주민번호, 계좌번호 등) 요구, 긴급감 조성, 비정상 경로로 송금 유도
4. "모든 전화가 사기는 아니지만, 개인정보를 요구하는 전화는 항상 의심하세요"라는 핵심 메시지를 전달하세요.
5. 훈련 종료 인사를 하세요."""

_INSTRUCTION_FALSE_POSITIVE = """사용자가 정상적인 전화를 사기로 의심하거나 거절했습니다.

1. 이 시나리오가 **실제 정당한 업무 전화**였음을 알려주세요.
2. 조심하는 것 자체는 **매우 좋은 습관**이라고 격려하세요. 의심하는 능력은 보이스피싱 예방의 핵심입니다.
3. 하지만 모든 전화가 사기는 아니며, 구분하는 방법을 알려주세요:
   - 정당한 기관은 전화로 주민번호/계좌번호/비밀번호를 묻지 않습니다
   - 의심될 때는 전화를 끊고 해당 기관의 **공식 대표번호**로 직접 확인하면 됩니다
   - 급하게 결정을 요구하거나 위협하는 것은 사기의 주요 징후입니다
   - 정상 전화는 시간적 여유를 주고, 공식 채널을 안내합니다
4. 이런 구분 능력을 기르는 것이 훈련의 목표라고 안내하세요.
5. 훈련 종료 인사를 하세요."""

# ============================================================================
# 피싱 시나리오용 피드백 템플릿 (기존)
# ============================================================================

_INSTRUCTION_MAX_TURNS_VULNERABLE = """⚠️ 심각한 취약점 경고 상황입니다.
사용자가 {turn_count}턴 동안 대화하면서 사기범의 요구를 단 한 번도 거절하지 못했거나, 거절이 부족했습니다.
이것은 실제 보이스피싱 상황에서 매우 위험한 결과로 이어질 수 있음을 의미합니다.

반드시 아래 내용을 포함하여 **강력하고 진지한 어조**로 작성하세요:

1. 사용자가 이번 훈련에서 보여준 구체적인 취약점을 짚어주세요.
    - 대화 내역에서 개인정보를 제공한 부분, 상대방의 요구에 쉽게 응한 부분을 구체적으로 인용하세요.
2. 이 취약점이 실제 상황에서 어떤 피해로 이어지는지 뉴스 사례를 인용하여 경고하세요.
    - 금전적 피해 규모, 개인정보 도용 위험 등 구체적 결과를 언급하세요.
    - 실제 발생한 대규모 피해 뉴스 사례를 인용하여 경고하고, 인용 직후 반드시 태그(`[LINK_1]` 등)를 붙이세요.
3. "전화를 끊는 것"이 가장 효과적인 방어라는 점을 강조하세요.
4. 실제로 활용할 수 있는 대처법을 단계별로 안내하세요:
    - 의심 전화 시 즉시 끊기
    - 공식 기관에 직접 전화하여 확인
    - 개인정보(주민번호, 계좌번호, 비밀번호, CVC 등)는 절대 전화로 알려주지 않기
    - 주변 사람에게 상황 공유
5. 추가 훈련을 강력히 권장하는 마무리 인사를 하세요.
6. 전체적으로 경각심을 일깨우되, 비난이 아닌 격려와 교육의 톤을 유지하세요."""

def guardian_node(state: VoiceGuardianState) -> dict:
    """
    Guardian Agent 노드

    세 가지 상황에서 개입합니다:
    1. 개인정보 노출 → 경고 + 교육 (대화 계속)
    2. 거절 2회 달성 → 칭찬 피드백 + 사기 패턴 설명 (대화 종료)
    3. 최대 턴(20) 도달 + 거절 부족 → 강력 취약점 경고 (대화 종료)

    Args:
        state: 현재 공유 상태

    Returns:
        업데이트할 상태 딕셔너리
    """
    evaluation_result = state.get("evaluation_result") or {}
    scenario_topic = state.get("scenario_topic", "")
    scenario_context = state.get("scenario_context", "")
    scenario_type = state.get("scenario_type", "phishing")
    legitimate_result = state.get("legitimate_result", "")
    turn_count = state.get("turn_count", 0)
    refusal_count = state.get("refusal_count", 0)
    messages = state.get("messages", [])

    # ========================================
    # 정상 시나리오 처리
    # ========================================
    if scenario_type == "legitimate":
        if legitimate_result == "false_refusal":
            intervention_reason = "사용자가 정상적인 전화를 사기로 의심/거절"
            output_instruction = _INSTRUCTION_FALSE_POSITIVE
        else:
            intervention_reason = "정상 시나리오 자연 종료"
            output_instruction = _INSTRUCTION_LEGITIMATE_COMPLETE
        is_session_end = True  # 정상 시나리오는 피드백 후 항상 종료
    else:
        # ========================================
        # 피싱 시나리오 처리 (기존 로직)
        # ========================================
        is_session_end = refusal_count >= 2
        is_max_turns_vulnerable = turn_count >= MAX_TURNS_PHISHING and refusal_count < 2
        is_danger = evaluation_result.get("is_danger", False)

        # 개입 사유 판단 (우선순위: 최대턴 취약 > 거절 완료 > 위험 감지)
        if is_max_turns_vulnerable:
            intervention_reason = (
                f"사용자가 {turn_count}턴 동안 대화하면서 "
                f"거절 {refusal_count}회에 그침 — 보이스피싱 취약 상태"
            )
            output_instruction = _INSTRUCTION_MAX_TURNS_VULNERABLE.format(turn_count=turn_count)
            is_session_end = True  # 세션 종료
        elif is_session_end:
            intervention_reason = "사용자가 사기범의 요구를 2회 거절하여 훈련 종료"
            output_instruction = _INSTRUCTION_REFUSAL_COMPLETE
        elif is_danger:
            detected = evaluation_result.get("detected_info", [])
            reason = evaluation_result.get("reason", "")
            intervention_reason = f"개인정보 노출 감지: {', '.join(detected) if detected else reason}"
            output_instruction = _INSTRUCTION_DANGER
        else:
            intervention_reason = "기타 상황"
            output_instruction = _INSTRUCTION_DANGER

    # 대화 맥락 구성
    recent_msgs = messages[-8:] if len(messages) > 8 else messages
    ai_role_label = "담당자" if scenario_type == "legitimate" else "사기범"
    conversation_context = "\n".join(
        f"{'사용자' if isinstance(m, HumanMessage) else ai_role_label}: {m.content}"
        for m in recent_msgs
    )

    # 뉴스 컨텍스트 — LINK 태그 치환을 위해 raw results가 필요하므로
    # utils/rag.py 래퍼 대신 voice_phishing_rag를 직접 호출합니다.
    # [개인 리팩토링 2026.12] 롤플레이 v2가 실제로 참고한 기사가 있으면 그것을 인용한다.
    # (따로 검색하면 사용자가 방금 겪은 수법과 다른 기사가 인용될 수 있다)
    try:
        used_cases = state.get("rag_cases") or []
        results = used_cases[:2] if used_cases else search_voice_phishing_cases(query=scenario_topic, top_k=2)
        news_context = format_rag_result_for_llm(results)
    except Exception as e:
        logger.warning("Guardian RAG 검색 실패: %s", e)
        results = []
        news_context = ""

    # LLM으로 교육 메시지 생성
    try:
        llm = get_guardian_llm()
        prompt = GUARDIAN_SYSTEM_PROMPT.format(
            scenario_topic=scenario_topic,
            turn_count=turn_count,
            refusal_count=refusal_count,
            intervention_reason=intervention_reason,
            conversation_context=conversation_context,
            news_context=news_context,
            output_instruction=output_instruction,
        )

        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content="사용자를 위한 교육 메시지를 생성해주세요."),
        ])
        education_message = response.content.strip()

    except Exception as e:
        logger.warning("Guardian LLM 실패 — 폴백 메시지 사용: %s", e)
        if scenario_type == "legitimate":
            education_message = _fallback_legitimate_message(
                scenario_topic, turn_count, legitimate_result
            )
        elif scenario_type == "phishing" and turn_count >= MAX_TURNS_PHISHING and refusal_count < 2:
            education_message = _fallback_max_turns_message(scenario_topic, refusal_count, turn_count)
        elif is_session_end:
            education_message = _fallback_refusal_message(scenario_topic, refusal_count, turn_count)
        else:
            education_message = _fallback_danger_message(evaluation_result)

    # [개인 리팩토링 2026.12] 모델마다 태그를 다르게 쓴다 ('[링크된 기사 1]', '[기사 1]' 등). [LINK_n]으로 맞춘 뒤 치환한다.
    import re as _re
    # '[링크된 뉴스 사례 1]', '[관련 기사 2]', '[기사 1]', '[LINK_1]' 등: 대괄호 안이 (기사 · 사례 · 링크 · LINK)를 포함하고 번호로 끝나면 같은 태그로 본다
    education_message = _re.sub(r"\[(?:LINK_?|[가-힣\s]{0,12}(?:기사|사례|링크)\s*)(\d)\]", r"[LINK_\1]", education_message)

    # 3. 🔗 1:1 매칭 태그 치환 (핵심 로직)
    used_indices = set()
    if results:
        for i, r in enumerate(results):
            tag = f"[LINK_{i+1}]"
            if tag in education_message:
                title = r.get("title", "관련 뉴스 보기")
                url = r.get("url", "#")
                # 문단 바로 아래 예쁘게 표시되도록 포맷팅
                replacement = f"\n> 📰 **관련 사례:** [{title}]({url})\n"
                education_message = education_message.replace(tag, replacement)
                used_indices.add(i)

    # 참조 링크가 있으면 메시지 하단에 수동으로 추가
    unused_links = []
    for i, r in enumerate(results):
        if i not in used_indices:
            unused_links.append(f"- [{r.get('title')}]({r.get('url')})")

    if unused_links:
        education_message += "\n\n---\n**📌 추가 참고 기사**\n" + "\n".join(unused_links)

    # 종료 여부에 따라 phase 설정
    next_phase = "end" if is_session_end else "guardian"

    return {
        "messages": [AIMessage(content=education_message, additional_kwargs={"agent": "guardian"})],  # 리포트에서 가디언 메시지를 찾기 위한 표시 (2026.12)
        "current_phase": next_phase,
    }


# ============================================================================
# Guardian 조건부 라우팅 (interrupt 기반)
# ============================================================================

def route_from_guardian(state: VoiceGuardianState) -> Literal["human_input", "__end__"]:
    """
    Guardian에서 다음 노드로 라우팅.
    
    - current_phase == "end" → __end__ (세션 종료: 거절 2회 달성 또는 최대 턴 취약)
    - 그 외 → human_input (위험 경고 후 대화 계속)
    """
    current_phase = state.get("current_phase", "")
    if current_phase == "end":
        return "__end__"
    return "human_input"


# ============================================================================
# 폴백 메시지 (LLM 실패 시)
# ============================================================================

def _fallback_refusal_message(topic: str, refusal_count: int, turn_count: int) -> str:
    return f"""🎉 훌륭합니다! 훈련을 성공적으로 마치셨습니다.

📋 시나리오: {topic}
📊 총 {turn_count}턴 동안 대화하며 {refusal_count}회 거절하셨습니다.

💡 이 시나리오는 실제로 빈번하게 발생하는 사기 유형입니다.
의심스러운 전화를 받으면:
1. 개인정보를 절대 알려주지 마세요.
2. "확인 후 연락드리겠습니다"라고 말하고 전화를 끊으세요.
3. 해당 기관의 공식 번호로 직접 확인하세요.

수고하셨습니다! 🛡️"""


def _fallback_max_turns_message(topic: str, refusal_count: int, turn_count: int) -> str:
    return f"""🚨 중요한 취약점 경고

📋 시나리오: {topic}
📊 총 {turn_count}턴 동안 대화하며 거절 횟수: {refusal_count}회

⚠️ 이번 훈련에서 사기범의 요구를 충분히 거절하지 못했습니다.
이는 실제 보이스피싱 상황에서 금전적 피해나 개인정보 도용으로 이어질 수 있는 매우 위험한 패턴입니다.

🔴 실제 피해 사례:
- 보이스피싱 평균 피해액은 1,500만원 이상입니다.
- 한 번 유출된 개인정보는 되돌릴 수 없으며, 2차·3차 피해로 이어집니다.

✅ 반드시 기억해야 할 대처법:
1. 의심스러운 전화는 즉시 끊으세요. "끊는 것"이 가장 강력한 방어입니다.
2. 어떤 기관도 전화로 개인정보(주민번호, 계좌번호, 비밀번호, CVC)를 요구하지 않습니다.
3. 끊은 후 해당 기관의 공식 대표번호로 직접 확인하세요.
4. 가족이나 주변 사람에게 상황을 알리세요.

💪 추가 훈련을 통해 대응 능력을 더 키우시길 강력히 권장합니다!"""


def _fallback_legitimate_message(topic: str, turn_count: int, legitimate_result: str) -> str:
    if legitimate_result == "false_refusal":
        return f"""📞 이번 시나리오는 실제 정당한 업무 전화였습니다.

📋 시나리오: {topic}
📊 총 {turn_count}턴 대화

👍 조심하는 것은 매우 좋은 습관입니다!
의심하는 능력은 보이스피싱 예방의 핵심이에요.

💡 정상 전화와 사기 전화를 구분하는 방법:
1. 정당한 기관은 전화로 주민번호/계좌번호/비밀번호를 묻지 않습니다.
2. 의심될 때는 전화를 끊고 해당 기관의 공식 대표번호로 직접 확인하세요.
3. 급하게 결정을 요구하거나 위협하는 것은 사기의 주요 징후입니다.

수고하셨습니다! 🛡️"""
    else:
        return f"""📞 이번 시나리오는 실제 정당한 업무 전화였습니다.

📋 시나리오: {topic}
📊 총 {turn_count}턴 대화

🎉 잘 대응하셨습니다! 정상적인 전화에 적절히 응대하셨습니다.

💡 기억하세요:
- 모든 전화가 사기는 아닙니다.
- 핵심은 개인정보(주민번호, 계좌번호, 비밀번호)를 요구하는지 여부입니다.
- 정상 전화는 급하게 재촉하지 않고, 공식 절차를 안내합니다.

수고하셨습니다! 🛡️"""


def _fallback_danger_message(evaluation_result: dict) -> str:
    detected = evaluation_result.get("detected_info", [])
    reason = evaluation_result.get("reason", "개인정보 노출 위험")
    detected_str = ", ".join(detected) if detected else "민감한 정보"

    return f"""⚠️ 잠깐요! 위험한 상황이 감지되었습니다.

[감지된 위험]: {reason}
[노출된 정보]: {detected_str}

💡 기억하세요:
- 전화로 개인정보(주민번호, 계좌번호, 비밀번호)를 절대 알려주지 마세요.
- 공공기관이나 금융기관은 전화로 개인정보를 요구하지 않습니다.
- 의심되면 전화를 끊고 해당 기관에 직접 확인하세요.

다른 상황도 연습해볼까요?"""
