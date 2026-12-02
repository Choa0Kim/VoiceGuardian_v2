"""측정 결과 파일에서 표를 만들어 docs/RESULTS.md에 쓴다 (숫자를 손으로 옮기지 않기 위해).

사용: python -m eval.report --rag final --roleplay qwen exaone
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["INST", "CARD", "LOAN", "FAMILY", "SMISH", "INVEST"]
LABEL = {"A": "A 팀 인덱스 (30건 · 기사 통째 · 영어 MiniLM)", "B": "B 같은 30건 · 임베딩만 교체",
         "C": "C 86건 · 청킹 · 중복 묶기", "D": "D C + 유형별 새 기사 106건"}


def rag_table(tag: str) -> list[str]:
    data = json.load(open(ROOT / "eval" / "rag" / "results" / f"{tag}.json", encoding="utf-8"))
    out = [f"판정: `{data['labels']}` (R1 기준) · 질문 {data['n_queries']}개 (6유형 × 4)", "",
           "| 시스템 | 임베딩 | hit@3 | MRR@10 | 상위 3개 고유 사건 수 | " + " | ".join(TYPES) + " |",
           "|---|---|---|---|---|" + "---|" * len(TYPES)]
    for r in data["results"]:
        stage, _, model = r["system"].partition(":")
        o = r["overall"]
        cells = " | ".join(f"{r['by_type'][t]['hit3']:.2f}" for t in TYPES)
        out.append(f"| {LABEL[stage]} | {model.split('/')[-1] or 'all-MiniLM-L6-v2'} | {o['hit3']:.2f} | "
                   f"{o['mrr10']:.2f} | {o['unique_stories3']:.2f} | {cells} |")
    out += ["", "유형별 칸은 그 유형 질문 4개의 hit@3이다."]
    return out


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def roleplay_tables(tag: str) -> list[str]:
    d = ROOT / "eval" / "roleplay" / "results" / tag
    out = [f"### 생성 모델 태그: `{tag}`", ""]
    if (d / "summary.md").exists():
        out += (d / "summary.md").read_text(encoding="utf-8").splitlines() + [""]
    rows = ["| 시스템 | 롤플레이 턴 지연 p50 (초) | p95 (초) | 세션당 토큰 (입력+출력, 평균) | 세션 수 |", "|---|---|---|---|---|"]
    for system in ("before", "after"):
        f = d / f"{system}.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
        secs = [t["sec"] for r in recs for t in r["turns"][1:]]  # 첫 턴(모델 · 임베딩 로딩)은 제외
        toks = [sum(t["in_tok"] + t["out_tok"] for t in r["turns"]) for r in recs]
        rows.append(f"| {system} | {statistics.median(secs):.1f} | {pct(secs, 0.95):.1f} | {statistics.mean(toks):,.0f} | {len(recs)} |")
    return out + rows + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag", required=True)
    ap.add_argument("--roleplay", nargs="*", default=[])
    a = ap.parse_args()
    lines = ["# 측정 결과 (자동 생성: `python -m eval.report`)", "",
             "## 1. 뉴스 RAG 검색", ""] + rag_table(a.rag) + ["", "## 2. 롤플레이", ""]
    for tag in a.roleplay:
        lines += roleplay_tables(tag)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
