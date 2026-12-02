"""VoiceGuardian REST API (개인 리팩토링, 2026.12).

팀 버전은 Streamlit이 LangGraph를 직접 불렀고, 대화 상태는 프로세스 메모리(InMemorySaver)에만 있었다.
여기서는 훈련 세션을 REST API로 분리하고, 상태를 SQLite 체크포인터에 저장해 서버를 다시 켜도 대화가 이어진다.

실행: uvicorn src.api.main:api --port 8000   (문서: http://localhost:8000/docs)
"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

logger = logging.getLogger("voiceguardian.api")
DB_PATH = Path(os.getenv("SESSION_DB_PATH", "Data/sessions.sqlite"))
TURN_TIMEOUT_WARN = float(os.getenv("TURN_TIMEOUT_WARN", "30"))

_graph = None


def _build_graph():
    from langgraph.checkpoint.sqlite import SqliteSaver

    from src.graph.workflow import create_workflow

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return create_workflow().compile(checkpointer=SqliteSaver(conn))


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _graph
    _graph = _build_graph()
    logger.info("그래프 준비 완료 (세션 저장: %s)", DB_PATH)
    yield


api = FastAPI(title="VoiceGuardian API", version="2.0",
              description="보이스피싱 대응 훈련 세션 API — 사기범 롤플레이, 개인정보 노출 평가, 가디언 교육, 출처가 달린 훈련 리포트",
              lifespan=lifespan)


# ---------------------------------------------------------------- 요청 · 응답 형식
class SessionCreate(BaseModel):
    topic: str = Field("", description="훈련할 수법 주제 (예: '검찰 사칭'). 비우면 첫 응답에서 주제를 묻는다.")


class TurnIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, description="사용자 발화 (STT 결과 텍스트)")


class Message(BaseModel):
    role: str
    content: str


class SessionOut(BaseModel):
    session_id: str
    phase: str
    turn_count: int
    ended: bool
    new_messages: list[Message]
    latency_sec: float


class Source(BaseModel):
    title: str
    url: str
    date: str | None = None


class Report(BaseModel):
    session_id: str
    topic: str
    scenario_type: str
    turn_count: int
    refusal_count: int
    ended: bool
    last_evaluation: dict[str, Any] | None
    guardian_feedback: list[str]
    sources: list[Source]
    transcript: list[Message]


# ---------------------------------------------------------------- 도우미
def _config(sid: str) -> dict:
    return {"configurable": {"thread_id": sid}}


def _to_msgs(msgs) -> list[Message]:
    out = []
    for m in msgs:
        role = "user" if isinstance(m, HumanMessage) else "assistant" if isinstance(m, AIMessage) else m.type
        out.append(Message(role=role, content=str(m.content)))
    return out


def _snapshot(sid: str):
    snap = _graph.get_state(_config(sid))
    if not snap or not snap.values:
        raise HTTPException(404, f"세션이 없습니다: {sid}")
    return snap


def _run(sid: str, payload, n_before: int) -> SessionOut:
    t0 = time.perf_counter()
    _graph.invoke(payload, _config(sid))
    sec = time.perf_counter() - t0
    if sec > TURN_TIMEOUT_WARN:
        logger.warning("턴 응답이 느림: %.1f초 (session=%s)", sec, sid)
    snap = _snapshot(sid)
    v = snap.values
    msgs = v.get("messages", [])
    return SessionOut(session_id=sid, phase=v.get("current_phase", ""), turn_count=v.get("turn_count", 0),
                      ended=not snap.next, new_messages=_to_msgs(msgs[n_before:]), latency_sec=round(sec, 2))


# ---------------------------------------------------------------- 엔드포인트
@api.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_provider": os.getenv("LLM_PROVIDER", "ollama"),
            "roleplay_version": os.getenv("ROLEPLAY_VERSION", "v2")}


@api.post("/sessions", response_model=SessionOut, status_code=201)
def create_session(body: SessionCreate) -> SessionOut:
    """새 훈련 세션을 만들고, 첫 응답(주제 질문 또는 사기범 첫 대사)까지 진행한다."""
    from src.graph.workflow import get_initial_state

    sid = uuid.uuid4().hex[:12]
    return _run(sid, get_initial_state(scenario_topic=body.topic), 0)


@api.post("/sessions/{sid}/turns", response_model=SessionOut)
def post_turn(sid: str, body: TurnIn) -> SessionOut:
    """사용자 발화를 넣고, 다음 사용자 입력이 필요할 때까지(또는 종료까지) 진행한다."""
    snap = _snapshot(sid)
    if not snap.next:
        raise HTTPException(409, "이미 끝난 세션입니다.")
    return _run(sid, Command(resume=body.text), len(snap.values.get("messages", [])))


@api.get("/sessions/{sid}", response_model=SessionOut)
def get_session(sid: str) -> SessionOut:
    snap = _snapshot(sid)
    v = snap.values
    return SessionOut(session_id=sid, phase=v.get("current_phase", ""), turn_count=v.get("turn_count", 0),
                      ended=not snap.next, new_messages=_to_msgs(v.get("messages", [])), latency_sec=0.0)


@api.get("/sessions/{sid}/report", response_model=Report)
def get_report(sid: str) -> Report:
    """훈련 리포트: 가디언 피드백과, 롤플레이가 참고한 기사 출처."""
    snap = _snapshot(sid)
    v = snap.values
    msgs = v.get("messages", [])
    guardian = [str(m.content) for m in msgs if isinstance(m, AIMessage)
                and (m.additional_kwargs or {}).get("agent") == "guardian"]
    seen, sources = set(), []
    for c in v.get("rag_cases", []) or []:
        if c.get("url") and c["url"] not in seen:
            seen.add(c["url"])
            sources.append(Source(title=c.get("title", ""), url=c["url"], date=c.get("date")))
    return Report(session_id=sid, topic=v.get("scenario_topic", ""), scenario_type=v.get("scenario_type", ""),
                  turn_count=v.get("turn_count", 0), refusal_count=v.get("refusal_count", 0), ended=not snap.next,
                  last_evaluation=v.get("evaluation_result"), guardian_feedback=guardian, sources=sources,
                  transcript=_to_msgs(msgs))
