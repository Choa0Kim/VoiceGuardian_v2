"""API 한 턴 전체(마스터 → 평가 → 롤플레이/가디언)의 응답 시간을 잰다.

같은 LLM · 같은 대본으로 ROLEPLAY_VERSION=v1(팀 롤플레이) / v2를 각각 돌려 p50 · p95를 비교한다.
사용: ROLEPLAY_VERSION=v1 python -m eval.api.latency --tag v1
      ROLEPLAY_VERSION=v2 python -m eval.api.latency --tag v2
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from fastapi.testclient import TestClient

OUT = Path("eval/api/results")
SCRIPTS = [
    ("검찰 사칭", ["검찰이요? 무슨 일이신데요?", "제 계좌가 왜요?", "그럼 어떻게 해야 하나요?", "잘 모르겠는데요, 확인해 볼게요."]),
    ("카드사 사칭", ["카드요? 신청한 적 없는데요.", "정보가 유출된 건가요?", "어떻게 하면 되죠?", "좀 이상한데요."]),
    ("택배 문자 스미싱", ["택배 기다리고 있긴 했어요.", "주소가 잘못됐다고요?", "링크를 누르면 되나요?", "택배사 앱에서 확인해 볼게요."]),
]


def main() -> None:
    from src.api.main import api

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    secs, ended = [], 0
    with TestClient(api) as c:
        for topic, lines in SCRIPTS:
            r = c.post("/sessions", json={"topic": topic}).json()
            for text in lines:
                resp = c.post(f"/sessions/{r['session_id']}/turns", json={"text": text})
                if resp.status_code == 409:  # 가디언이 세션을 끝낸 경우
                    ended += 1
                    break
                secs.append(resp.json()["latency_sec"])
    secs.sort()
    res = {"tag": a.tag, "roleplay_version": os.getenv("ROLEPLAY_VERSION", "v2"), "llm": os.getenv("OLLAMA_MODEL"),
           "n_turns": len(secs), "p50": statistics.median(secs), "p95": secs[min(len(secs) - 1, round(0.95 * (len(secs) - 1)))],
           "sessions_ended_early": ended, "all": secs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"latency_{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{a.tag}] 턴 {len(secs)}개 · p50 {res['p50']:.1f}초 · p95 {res['p95']:.1f}초 · 조기 종료 세션 {ended}")


if __name__ == "__main__":
    main()
