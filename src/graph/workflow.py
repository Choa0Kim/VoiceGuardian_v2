# VoiceGuardian LangGraph 워크플로우
# 멀티 에이전트 시스템의 StateGraph 정의
# interrupt() 기반: 전체 세션이 하나의 LangSmith trace로 추적됨

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

from .state import VoiceGuardianState, validate_state
from ..agents.master import master_node, route_from_master
import os

from ..agents.roleplay_agent import roleplay_node as roleplay_node_v1
from ..agents.roleplay_v2 import roleplay_v2_node

# [개인 리팩토링 2026.12] ROLEPLAY_VERSION=v1이면 팀 롤플레이, v2(기본)면 RAG v2 롤플레이
roleplay_node = roleplay_node_v1 if os.getenv("ROLEPLAY_VERSION", "v2") == "v1" else roleplay_v2_node
from ..agents.evaluator import evaluate_node, route_from_evaluator
from ..agents.guardian import guardian_node, route_from_guardian


# ============================================================================
# human_input 노드: interrupt()로 사용자 입력을 기다림
# ============================================================================

def human_input_node(state: VoiceGuardianState) -> dict:
    """
    사용자 입력을 기다리는 노드.
    
    interrupt()를 호출하여 그래프 실행을 일시정지합니다.
    Command(resume=user_text)로 재개하면 user_text가 반환됩니다.
    """
    user_input = interrupt("사용자 입력을 기다리는 중...")
    return {"user_input": user_input}


def create_workflow() -> StateGraph:
    """
    VoiceGuardian 워크플로우를 생성합니다.
    
    interrupt() 기반 흐름:
    
    ```
    [START] ──> [master] ──┬──> [roleplay] ──> [human_input] ──> [master] (루프)
                           ├──> [evaluate] ──┬──> [roleplay]
                           │                 └──> [guardian]
                           └──> [human_input] (주제 선택 대기)
    
    [guardian] ──┬──> [human_input] (대화 계속)
                └──> [END] (세션 종료: 거절 2회)
    ```
    
    1. master: 현재 상태 분석 및 하위 에이전트 지시 생성
    2. roleplay: 보이스피싱범 역할 대사 생성
    3. evaluate: 사용자 응답 평가 (개인정보 노출 여부)
    4. guardian: 위험 상황 시 교육 메시지 제공
    5. human_input: interrupt()로 사용자 입력 대기 → master로 복귀
    
    Returns:
        컴파일되지 않은 StateGraph 인스턴스
    """
    workflow = StateGraph(VoiceGuardianState)
    
    # 노드 추가
    workflow.add_node("master", master_node)
    workflow.add_node("roleplay", roleplay_node)
    workflow.add_node("evaluate", evaluate_node)
    workflow.add_node("guardian", guardian_node)
    workflow.add_node("human_input", human_input_node)
    
    # 진입점 설정
    workflow.set_entry_point("master")
    
    # Master에서 조건부 라우팅
    workflow.add_conditional_edges(
        "master",
        route_from_master,
        {
            "roleplay": "roleplay",
            "evaluate": "evaluate",
            "guardian": "guardian",
            "human_input": "human_input",
            "__end__": END,
        }
    )
    
    # Roleplay → human_input (사용자 입력 대기)
    workflow.add_edge("roleplay", "human_input")
    
    # Evaluate에서 조건부 라우팅 (safe/danger+refusal)
    workflow.add_conditional_edges(
        "evaluate",
        route_from_evaluator,
        {
            "roleplay": "roleplay",
            "guardian": "guardian",
        }
    )
    
    # Guardian에서 조건부 라우팅 (종료/계속)
    workflow.add_conditional_edges(
        "guardian",
        route_from_guardian,
        {
            "human_input": "human_input",
            "__end__": END,
        }
    )
    
    # human_input → master (루프: 사용자 입력 후 다시 master로)
    workflow.add_edge("human_input", "master")
    
    return workflow


# ============================================================================
# 컴파일 (InMemorySaver checkpointer 포함)
# ============================================================================

checkpointer = InMemorySaver()


def compile_workflow():
    """
    워크플로우를 컴파일하여 실행 가능한 앱을 반환합니다.
    InMemorySaver checkpointer를 사용하여 interrupt/resume을 지원합니다.
    """
    workflow = create_workflow()
    return workflow.compile(checkpointer=checkpointer)


# 기본 컴파일된 앱 (import 시 바로 사용 가능)
app = compile_workflow()


def get_initial_state(
    scenario_topic: str = "",
    user_input: str = ""
) -> VoiceGuardianState:
    """
    초기 상태를 생성합니다.
    """
    return {
        "messages": [],
        "current_phase": "init",
        "evaluation_result": None,
        "scenario_topic": scenario_topic,
        "turn_count": 0,
        "user_input": user_input,
        "master_instruction": "",
        "long_term_summary": "",
        "refusal_count": 0,
        "scenario_context": "",
        "scenario_type": "phishing",
        "legitimate_result": "",
    }


def run_single_turn(
    state: VoiceGuardianState | None = None,
    user_input: str = "",
    thread_id: str = "default",
) -> dict:
    """
    단일 턴을 실행합니다.
    
    - 첫 호출 (state 제공): 워크플로우를 시작하고 human_input에서 interrupt됨
    - 이후 호출 (user_input 제공): Command(resume=...)로 재개
    
    Args:
        state: 초기 상태 (첫 호출에만 필요)
        user_input: 사용자 입력 (재개 시)
        thread_id: 세션 ID (동일 thread_id면 동일 세션)
        
    Returns:
        최신 상태 스냅샷
    """
    config = {"configurable": {"thread_id": thread_id}}
    
    if user_input:
        # 재개: interrupt에서 돌아옴
        app.invoke(Command(resume=user_input), config)
    else:
        # 첫 호출: 초기 상태로 시작
        if state:
            state = validate_state(state)
        app.invoke(state or {}, config)
    
    # checkpointer에서 최신 상태를 가져옴
    snapshot = app.get_state(config)
    return snapshot.values
