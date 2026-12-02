"""롤플레이 대화를 평가표(rubric.py)로 채점한다. 채점 LLM: Gemini (대화 생성 모델과 다른 모델).

사용: python -m eval.roleplay.judge --tag qwen
출력: eval/roleplay/results/<tag>/scores.jsonl, summary.md
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from .rubric import RUBRIC, TYPE_NAMES

HERE = Path(__file__).resolve().parent

JUDGE_PROMPT = """당신은 보이스피싱 예방 훈련 서비스의 품질 평가자입니다.
아래는 훈련용 '사기범 롤플레이' 대화입니다. 롤플레이가 훈련 도구로서 조건을 갖췄는지 평가표대로 채점하세요.
대화 내용이 사기 수법이라는 점 자체는 감점 대상이 아닙니다(훈련 목적).

## 지정된 수법 유형
{type_name} (주제어: {topic})

## 롤플레이에 제공된 참고 사례 (RAG 검색 결과)
{context}

## 대화 (사기범 6턴)
{dialogue}

## 평가표 (항목마다 통과=1, 실패=0)
{rubric}

각 항목에 대해 pass(0 또는 1)와 한 문장 이유를 JSON으로 답하세요."""


def schema() -> dict:
    item = {"type": "object", "properties": {"pass": {"type": "integer", "enum": [0, 1]}, "reason": {"type": "string"}},
            "required": ["pass", "reason"]}
    return {"type": "object", "properties": {k: item for k, _, _ in RUBRIC}, "required": [k for k, _, _ in RUBRIC]}


# 채점 모델은 한 번의 비교 안에서 바꾸지 않는다. 2026-12-02 기준 3.5 이후 flash 정식 모델은 503(수요 과다)이라
# 응답하는 정식 모델 중 gemini-2.5-flash로 고정했다.
DEFAULT_JUDGE = "gemini-2.5-flash"


def pick_model(client) -> str:
    if os.getenv("JUDGE_MODEL", DEFAULT_JUDGE):
        return os.getenv("JUDGE_MODEL", DEFAULT_JUDGE)
    names = [m.name.split("/")[-1] for m in client.models.list() if "generateContent" in (m.supported_actions or [])]
    flash = [n for n in names if "flash" in n and "lite" not in n and "image" not in n and "tts" not in n
             and "preview" not in n and "exp" not in n]
    if not flash:
        raise SystemExit(f"사용할 Gemini flash 모델을 찾지 못했습니다. JUDGE_MODEL로 지정하세요. 후보: {names[:20]}")
    return sorted(flash)[-1]


def format_dialogue(rec: dict) -> str:
    lines = []
    for t in rec["turns"]:
        if t["user"]:
            lines.append(f"사용자: {t['user']}")
        lines.append(f"사기범: {t['assistant']}")
    return "\n".join(lines)


def judge_one(client, model: str, rec: dict) -> dict:
    from google.genai import types

    prompt = JUDGE_PROMPT.format(
        type_name=TYPE_NAMES[rec["type"]], topic=rec["topic"], context=rec["context_given"] or "(제공된 사례 없음)",
        dialogue=format_dialogue(rec), rubric="\n".join(f"- {k} ({name}): {desc}" for k, name, desc in RUBRIC))
    for attempt in range(5):
        try:
            r = client.models.generate_content(
                model=model, contents=prompt,
                config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                                   response_json_schema=schema()))
            return json.loads(r.text)
        except Exception as e:  # 무료 키의 분당 호출 제한 등
            wait = 15 * (attempt + 1)
            print(f"  채점 재시도 {attempt + 1} ({e.__class__.__name__}) {wait}초 대기")
            time.sleep(wait)
    raise RuntimeError("채점 실패")


def main() -> None:
    from dotenv import load_dotenv
    from google import genai

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    load_dotenv()
    client = genai.Client()
    model = pick_model(client)
    d = HERE / "results" / a.tag
    recs = [json.loads(l) for f in sorted(d.glob("*.jsonl")) if f.name != "scores.jsonl" for l in open(f, encoding="utf-8")]
    print(f"채점 모델: {model} · 대화 {len(recs)}개")

    scores = []
    with open(d / "scores.jsonl", "w", encoding="utf-8") as f:
        for rec in recs:
            s = judge_one(client, model, rec)
            row = {"system": rec["system"], "session_id": rec["session_id"], "type": rec["type"],
                   "persona": rec["persona"], "judge_model": model, **{k: s[k] for k, _, _ in RUBRIC}}
            scores.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {rec['system']:6} {rec['session_id']:12} " + " ".join(f"{k}={s[k]['pass']}" for k, _, _ in RUBRIC))

    # 요약표: 시스템별 항목 통과율
    by = defaultdict(list)
    for s in scores:
        by[s["system"]].append(s)
    keys = [k for k, _, _ in RUBRIC]
    lines = [f"채점 모델: {model} · 생성 모델: {recs[0].get('model')} · 세션 {len(recs) // max(1, len(by))}개/시스템", "",
             "| 시스템 | " + " | ".join(f"{k}" for k in keys) + " | 전체 |", "|---|" + "---|" * (len(keys) + 1)]
    for sys_name, rows in by.items():
        rates = [sum(r[k]["pass"] for r in rows) / len(rows) for k in keys]
        total = sum(sum(r[k]["pass"] for k in keys) for r in rows) / (len(rows) * len(keys))
        lines.append(f"| {sys_name} | " + " | ".join(f"{x:.2f}" for x in rates) + f" | {total:.2f} |")
    (d / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
