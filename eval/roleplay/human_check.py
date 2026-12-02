"""LLM 채점이 사람 판단과 맞는지 확인하는 블라인드 직접 채점.

make : 대화 일부를 시스템 이름을 가리고 섞어서 채점표(CSV)로 만든다.
agree: 사람이 채운 채점표와 LLM 채점(scores.jsonl)의 항목별 일치율을 계산한다.

사용: python -m eval.roleplay.human_check make  --tag human_final --before-tag exaone --after-tag exaone_v23
      python -m eval.roleplay.human_check agree --tag human_final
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


def make(tag: str, n: int, before_tag: str, after_tag: str) -> None:
    """before_tag의 before 대화와 after_tag의 after 대화에서 n/2개씩 뽑아 섞는다 (최종 비교를 검증하는 표본)."""
    d = HERE / "results" / tag
    d.mkdir(parents=True, exist_ok=True)
    before = [json.loads(l) for l in open(HERE / "results" / before_tag / "before.jsonl", encoding="utf-8")]
    after = [json.loads(l) for l in open(HERE / "results" / after_tag / "after.jsonl", encoding="utf-8")]
    random.seed(7)
    picked = random.sample(before, n // 2) + random.sample(after, n - n // 2)
    random.shuffle(picked)
    key = {}
    with open(d / "human_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["번호", "수법 유형", "참고 사례(롤플레이에 제공됨)", "대화"] + [f"{k} {name} (1/0)" for k, name, _ in RUBRIC])
        for i, r in enumerate(picked, 1):
            key[i] = {"system": r["system"], "session_id": r["session_id"],
                      "tag": before_tag if r["system"] == "before" else after_tag}
            w.writerow([i, TYPE_NAMES[r["type"]], (r["context_given"] or "(없음)")[:1500], format_dialogue(r)] + [""] * len(RUBRIC))
    (d / "human_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"채점표: {d / 'human_sheet.csv'} ({n}개, 시스템 이름은 human_key.json에 따로 보관)")
    print("평가표:")
    for k, name, desc in RUBRIC:
        print(f"  {k} {name}: {desc}")


def agree(tag: str) -> None:
    d = HERE / "results" / tag
    key = json.loads((d / "human_key.json").read_text(encoding="utf-8"))
    llm = {}
    for t in {v["tag"] for v in key.values()}:
        for s in map(json.loads, open(HERE / "results" / t / "scores.jsonl", encoding="utf-8")):
            llm[(t, s["system"], s["session_id"])] = s  # 태그까지 키에 넣는다 (v2.0 · v2.3에 같은 세션 이름이 있다)
    rows = list(csv.DictReader(open(d / "human_sheet.csv", encoding="utf-8-sig")))
    total = same = 0
    per = {k: [0, 0] for k, _, _ in RUBRIC}
    for row in rows:
        k = key[row["번호"]]
        s = llm[(k["tag"], k["system"], k["session_id"])]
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
    for system in ("before", "after"):
        hs = ls = n = 0
        for row in rows:
            k = key[row["번호"]]
            if k["system"] != system:
                continue
            s = llm[(k["tag"], k["system"], k["session_id"])]
            for code, name, _ in RUBRIC:
                h = row[f"{code} {name} (1/0)"].strip()
                if h in ("0", "1"):
                    hs += int(h); ls += s[code]["pass"]; n += 1
        if n:
            print(f"  {system}: 사람 통과율 {hs}/{n} = {hs / n:.2f} · LLM 통과율 {ls}/{n} = {ls / n:.2f}")
    for code, (a, b) in per.items():
        print(f"  {code}: {a}/{b}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "agree"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--before-tag", default="exaone")
    ap.add_argument("--after-tag", default="exaone_v23")
    a = ap.parse_args()
    make(a.tag, a.n, a.before_tag, a.after_tag) if a.cmd == "make" else agree(a.tag)
