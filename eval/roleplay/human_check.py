"""LLM 채점이 사람 판단과 맞는지 확인하는 블라인드 직접 채점.

make : 대화 일부를 시스템 이름을 가리고 섞어서 채점표(CSV)로 만든다.
agree: 사람이 채운 채점표와 LLM 채점(scores.jsonl)의 항목별 일치율을 계산한다.

사용: python -m eval.roleplay.human_check make  --tag exaone --n 6
      python -m eval.roleplay.human_check agree --tag exaone
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .judge import format_dialogue
from .rubric import RUBRIC, TYPE_NAMES

HERE = Path(__file__).resolve().parent


def make(tag: str, n: int) -> None:
    d = HERE / "results" / tag
    recs = [json.loads(l) for f in ("before.jsonl", "after.jsonl") for l in open(d / f, encoding="utf-8")]
    random.seed(7)
    picked = random.sample(recs, n)
    key = {}
    with open(d / "human_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["번호", "수법 유형", "참고 사례(롤플레이에 제공됨)", "대화"] + [f"{k} {name} (1/0)" for k, name, _ in RUBRIC])
        for i, r in enumerate(picked, 1):
            key[i] = {"system": r["system"], "session_id": r["session_id"]}
            w.writerow([i, TYPE_NAMES[r["type"]], (r["context_given"] or "(없음)")[:1500], format_dialogue(r)] + [""] * len(RUBRIC))
    (d / "human_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"채점표: {d / 'human_sheet.csv'} ({n}개, 시스템 이름은 human_key.json에 따로 보관)")
    print("평가표:")
    for k, name, desc in RUBRIC:
        print(f"  {k} {name}: {desc}")


def agree(tag: str) -> None:
    d = HERE / "results" / tag
    key = json.loads((d / "human_key.json").read_text(encoding="utf-8"))
    llm = {(s["system"], s["session_id"]): s for s in map(json.loads, open(d / "scores.jsonl", encoding="utf-8"))}
    rows = list(csv.DictReader(open(d / "human_sheet.csv", encoding="utf-8-sig")))
    total = same = 0
    per = {k: [0, 0] for k, _, _ in RUBRIC}
    for row in rows:
        k = key[row["번호"]]
        s = llm[(k["system"], k["session_id"])]
        for code, name, _ in RUBRIC:
            h = row[f"{code} {name} (1/0)"].strip()
            if h not in ("0", "1"):
                continue
            ok = int(h) == s[code]["pass"]
            per[code][0] += ok
            per[code][1] += 1
            same += ok
            total += 1
    print(f"사람 · LLM 채점 일치: {same}/{total} = {same / max(total, 1):.2f}")
    for code, (a, b) in per.items():
        print(f"  {code}: {a}/{b}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "agree"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    make(a.tag, a.n) if a.cmd == "make" else agree(a.tag)
