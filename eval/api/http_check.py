"""실행 중인 API 서버(예: docker compose up)에 HTTP로 붙어 동작을 확인한다.

step1: /health → 세션 생성 → 사용자 1턴 → session_id 저장
step2: (컨테이너 재시작 후) 같은 세션 조회 → 1턴 더 → 리포트 출처 확인

사용: python -m eval.api.http_check step1 --base http://localhost:8000
      docker compose restart api
      python -m eval.api.http_check step2 --base http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

STATE = Path("eval/.cache/http_check.json")


def wait_ready(c: httpx.Client, timeout: float = 600) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = c.get("/health")
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(3)
    raise SystemExit("서버가 준비되지 않았습니다.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["step1", "step2"])
    ap.add_argument("--base", default="http://localhost:8000")
    a = ap.parse_args()
    with httpx.Client(base_url=a.base, timeout=300) as c:
        print("health:", wait_ready(c))
        if a.step == "step1":
            r = c.post("/sessions", json={"topic": "카드사 사칭"}).json()
            print("세션 생성:", r["session_id"], f"({r['latency_sec']}초)", r["new_messages"][-1]["content"][:80])
            r2 = c.post(f"/sessions/{r['session_id']}/turns", json={"text": "카드요? 저 신청한 적 없는데요."}).json()
            print("1턴:", f"({r2['latency_sec']}초)", r2["new_messages"][-1]["content"][:80])
            n = len(c.get(f"/sessions/{r['session_id']}").json()["new_messages"])
            STATE.parent.mkdir(parents=True, exist_ok=True)
            STATE.write_text(json.dumps({"sid": r["session_id"], "n_msgs": n}))
        else:
            saved = json.loads(STATE.read_text())
            s = c.get(f"/sessions/{saved['sid']}")
            if s.status_code != 200:
                raise SystemExit(f"재시작 후 세션 없음: {s.status_code} {s.text[:200]}")
            n = len(s.json()["new_messages"])
            print("재시작 후 조회: 메시지", n, "개 (저장 시", saved["n_msgs"], "개)")
            r3 = c.post(f"/sessions/{saved['sid']}/turns", json={"text": "정보가 유출된 건가요? 어떻게 해야 하죠?"})
            print("이어서 2턴:", r3.status_code, r3.json()["new_messages"][-1]["content"][:80] if r3.status_code == 200 else r3.text[:200])
            rep = c.get(f"/sessions/{saved['sid']}/report").json()
            print("리포트 출처:", [x["title"][:30] for x in rep["sources"]])
            print("결과:", "통과 — 컨테이너 재시작 후에도 대화가 이어짐" if n == saved["n_msgs"] and r3.status_code == 200 else "실패")


if __name__ == "__main__":
    main()
