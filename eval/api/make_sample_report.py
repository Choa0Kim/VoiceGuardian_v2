"""실행 중인 API에서 '거절 → 가디언 개입'으로 끝나는 세션을 만들고 리포트를 docs/sample_report.json에 저장한다.

사용: python -m eval.api.make_sample_report --base http://localhost:8000 --topic "카드사 사칭"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

REFUSALS = ["어디시라고요? 저는 그런 거 신청한 적 없어요.", "못 믿겠어요. 카드사 대표번호로 제가 직접 확인할게요.",
            "개인정보는 전화로 못 알려 드려요. 끊겠습니다.", "필요 없어요. 끊을게요.", "신고하겠습니다. 끊어요."]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--topic", default="카드사 사칭")
    a = ap.parse_args()
    with httpx.Client(base_url=a.base, timeout=300) as c:
        s = c.post("/sessions", json={"topic": a.topic}).json()
        sid = s["session_id"]
        print("세션", sid, "|", s["new_messages"][-1]["content"][:70])
        for text in REFUSALS:
            r = c.post(f"/sessions/{sid}/turns", json={"text": text})
            if r.status_code != 200:
                break
            j = r.json()
            print(f"  사용자: {text} → ({j['latency_sec']}초) {j['new_messages'][-1]['content'][:70]}")
            if j["ended"]:
                break
        rep = c.get(f"/sessions/{sid}/report").json()
    Path("docs/sample_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("종료:", rep["ended"], "| 가디언 피드백", len(rep["guardian_feedback"]), "| 출처", len(rep["sources"]))


if __name__ == "__main__":
    main()
