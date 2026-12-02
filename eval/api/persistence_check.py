"""서버를 다시 켜도 훈련 세션이 이어지는지 확인한다 (팀 버전 InMemorySaver는 재시작하면 대화가 사라진다).

1단계(프로세스 A): 세션 생성 → 사용자 1턴 → session_id 저장 후 종료
2단계(프로세스 B): 같은 SQLite에서 세션 조회 → 사용자 1턴 더 → 대화 기록이 이어졌는지 확인

사용: python -m eval.api.persistence_check step1
      python -m eval.api.persistence_check step2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

STATE = Path("eval/.cache/persistence_check.json")


def main(step: str) -> None:
    from src.api.main import api

    with TestClient(api) as c:
        if step == "step1":
            r = c.post("/sessions", json={"topic": "검찰 사칭"}).json()
            print("세션 생성:", r["session_id"], f"({r['latency_sec']}초)", r["new_messages"][-1]["content"][:80])
            r2 = c.post(f"/sessions/{r['session_id']}/turns", json={"text": "검찰이요? 무슨 일이신데요?"}).json()
            print("1턴:", f"({r2['latency_sec']}초)", r2["new_messages"][-1]["content"][:80])
            STATE.parent.mkdir(parents=True, exist_ok=True)
            STATE.write_text(json.dumps({"sid": r["session_id"], "n_msgs": len(c.get(f"/sessions/{r['session_id']}").json()["new_messages"])}))
        else:
            saved = json.loads(STATE.read_text())
            s = c.get(f"/sessions/{saved['sid']}").json()
            print("재시작 후 조회: 메시지", len(s["new_messages"]), "개 (저장 시", saved["n_msgs"], "개)")
            resp = c.post(f"/sessions/{saved['sid']}/turns", json={"text": "제 계좌가 왜요? 처음 듣는데요."})
            if resp.status_code != 200:
                print("2턴 응답 오류:", resp.status_code, resp.text[:300])
                return
            r3 = resp.json()
            print("이어서 2턴:", f"({r3['latency_sec']}초)", r3["new_messages"][-1]["content"][:80])
            rep = c.get(f"/sessions/{saved['sid']}/report").json()
            print("리포트 출처:", [s["title"][:30] for s in rep["sources"]])
            ok = len(s["new_messages"]) == saved["n_msgs"] and rep["turn_count"] >= 2
            print("결과:", "통과 — 재시작 후에도 대화가 이어짐" if ok else "실패")


if __name__ == "__main__":
    main(sys.argv[1])
