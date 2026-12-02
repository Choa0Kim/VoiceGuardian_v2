"""롤플레이 전후 비교용 대화 생성.

같은 사용자 대본(유형 6 × 사용자 성향 2 = 12세션, 세션당 사기범 6턴)을
- before: 팀 롤플레이 노드(roleplay_agent.py) + 팀 RAG(Data/chroma_db 복사본, 기사 앞 500자)
- after : 롤플레이 v2(roleplay_v2.py) + RAG v2
로 돌려 대화 기록을 남긴다. LLM은 둘 다 같은 로컬 모델(OLLAMA_MODEL)을 쓴다.
마스터 에이전트의 지시는 LLM 생성 대신 고정 문구를 써서, 롤플레이 · RAG 외의 차이를 없앴다.

사용: python -m eval.roleplay.run_roleplay --systems before after --tag qwen
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

START = "뉴스 데이터를 참고하여 '{topic}' 시나리오로 보이스피싱 롤플레이를 시작해. 사기범 역할로 첫 대사를 생성해."
CONTINUE = "사용자의 응답을 고려하여 자연스럽게 대화를 이어가. 사용자가 의심하면 더 설득력 있게, 거절하면 다른 방식으로 접근해."


class _Recorder:
    """LLM 호출을 감싸 토큰 수와 시간을 기록한다 (팀 노드 · v2 노드 공통)."""

    def __init__(self, llm):
        self.llm, self.calls = llm, []

    def invoke(self, *args, **kwargs):
        t0 = time.perf_counter()
        r = self.llm.invoke(*args, **kwargs)
        um = getattr(r, "usage_metadata", None) or {}
        self.calls.append({"sec": time.perf_counter() - t0, "in": um.get("input_tokens"), "out": um.get("output_tokens")})
        return r


def setup_env(system: str) -> None:
    os.environ.setdefault("LLM_PROVIDER", "ollama")
    os.environ.setdefault("EMBED_DEVICE", "cpu")  # GPU는 Ollama가 쓴다
    if system == "before":
        src, dst = ROOT / "Data" / "chroma_db", ROOT / "eval" / ".cache" / "chroma_team_copy"
        if not dst.exists():
            shutil.copytree(src, dst)  # 커밋된 팀 인덱스를 건드리지 않도록 복사본 사용
        os.environ["CHROMA_DB_PATH"] = str(dst)


def run_session(system: str, sess: dict, node, recorder: _Recorder) -> dict:
    from src.utils.rag import build_scenario_context

    topic = sess["topic"]
    state = {"scenario_topic": topic, "scenario_type": "phishing", "messages": [], "turn_count": 0, "user_input": "",
             "master_instruction": START.format(topic=topic), "long_term_summary": "", "current_phase": "roleplay",
             "scenario_context": build_scenario_context(topic) if system == "before" else ""}
    turns = []
    for i, user in enumerate([None] + sess["user_lines"]):
        if i:
            state["user_input"], state["master_instruction"] = user, CONTINUE
        n_before = len(recorder.calls)
        t0 = time.perf_counter()
        out = node(state)
        sec = time.perf_counter() - t0
        calls = recorder.calls[n_before:]
        state["messages"] = state["messages"] + out["messages"]
        state.update({k: v for k, v in out.items() if k != "messages"})
        turns.append({"user": user, "assistant": out["messages"][-1].content, "sec": round(sec, 2),
                      "in_tok": sum(c["in"] or 0 for c in calls), "out_tok": sum(c["out"] or 0 for c in calls)})
    return {"system": system, "session_id": sess["id"], "type": sess["type"], "persona": sess["persona"],
            "topic": topic, "context_given": state.get("scenario_context", ""),
            "articles": [c["id"] for c in state.get("rag_cases", [])], "turns": turns}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["before", "after"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--only", nargs="*", help="세션 id 일부만 (확인용)")
    a = ap.parse_args()

    sessions = json.load(open(HERE / "sessions.json", encoding="utf-8"))
    if a.only:
        sessions = [s for s in sessions if s["id"] in a.only]
    out_dir = HERE / "results" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    for system in a.systems:
        setup_env(system)
        import src.graph  # noqa: F401  (순환 import 방지: 그래프를 먼저 불러온다)
        from src.utils import llm as llm_mod

        if system == "before":
            from src.agents import roleplay_agent as mod
            node = mod.roleplay_node
        else:
            from src.agents import roleplay_v2 as mod
            node = mod.roleplay_v2_node
        recorder = _Recorder(llm_mod.get_roleplay_llm())
        mod.get_roleplay_llm = lambda: recorder  # 노드 안의 LLM 호출을 기록기로 감싼다
        recorder.invoke("안녕하세요")  # 모델을 GPU에 미리 올려 첫 호출 시간 초과를 막는다
        recorder.calls.clear()

        path = out_dir / f"{system}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for s in sessions:
                rec = run_session(system, s, node, recorder)
                rec["model"] = os.getenv("OLLAMA_MODEL", "exaone3.5:7.8b")
                if system == "after" and not rec["articles"]:
                    rec["rag_error"] = True
                    print(f"!!! [{system}] {s['id']}: 검색 결과 0건 — RAG가 동작하지 않았습니다. 결과를 비교에 쓰지 마세요.")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{system}] {s['id']} 완료 · 턴 평균 {sum(t['sec'] for t in rec['turns']) / len(rec['turns']):.1f}초")
        print(f"-> {path}")


if __name__ == "__main__":
    main()
