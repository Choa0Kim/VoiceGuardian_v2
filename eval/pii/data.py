"""개인정보 탐지 v10 학습 · 평가 데이터.

- GPT 대화 794문장(research/pii_2026-02/pii_학습데이터2.txt)을 고정 시드로 층화 분할: 학습 70% / 시험 30%
  (공모전 노트북의 원래 비율). 학습 쪽에서 15%를 검증용(기준값 고르기)으로 다시 떼어 낸다. 시험 세트는 최종 비교에만 쓴다.
- 입력 형태: 서비스와 같게 (직전 사기범 발화, 사용자 발화)의 문장 쌍. 대화가 아닌 문장은 단독 입력.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from eval.pii.run_eval import load_items

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def to_pair(text: str) -> tuple[str | None, str]:
    """'A: 질문\\nB: 답변\\nA: 확인' → ('질문', '답변'). 대화가 아니면 (None, 문장)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not any(re.match(r"^B\s*[:：]", l) for l in lines):
        return None, text.strip()
    ctx, user = [], []
    for l in lines:
        if re.match(r"^B\s*[:：]", l):
            user.append(re.sub(r"^B\s*[:：]\s*", "", l))
        elif re.match(r"^A\s*[:：]", l) and not user:  # 첫 사용자 발화 앞의 질문만 문맥으로 (서비스에는 뒤 확인 멘트가 없다)
            ctx.append(re.sub(r"^A\s*[:：]\s*", "", l))
    return (" ".join(ctx) or None), " ".join(user)


def split() -> dict[str, list[dict]]:
    items = load_items()
    rng = random.Random(SEED)
    out = {"train": [], "dev": [], "test": []}
    for label in (0, 1):
        group = [it for it in items if it["label"] == label]
        rng.shuffle(group)
        n_test = round(len(group) * 0.3)
        test, rest = group[:n_test], group[n_test:]
        n_dev = round(len(rest) * 0.15)
        out["test"] += test
        out["dev"] += rest[:n_dev]
        out["train"] += rest[n_dev:]
    for k in out:
        for it in out[k]:
            it["context"], it["utterance"] = to_pair(it["text"])
    return out


def generator_sentences(n: int, seed: int = 7) -> list[dict]:
    """공모전 노트북(셀 24)의 생성기로 만든 단독 문장 — v9가 배운 숫자 함정 구분을 잊지 않게 섞는다."""
    nb = json.load(open(ROOT / "research" / "pii_2026-02" / "2_8_작업.ipynb", encoding="utf-8"))
    src = "".join(nb["cells"][24]["source"])
    fn = src[src.index("def generate_hardcore_data"):src.index("# 데이터 생성 및 저장")]
    fn = fn.replace("return pd.DataFrame(data)", "return data").replace("print(", "(lambda *a, **k: None)(")
    ns = {"random": random}
    random.seed(seed)
    exec(fn, ns)  # 저장소에 있는 본인 노트북 코드 (순수 파이썬, 외부 입력 없음)
    seen, out = set(), []
    for it in ns["generate_hardcore_data"](n * 3):
        if it["text"] not in seen:
            seen.add(it["text"])
            out.append({"text": it["text"], "label": it["label"], "context": None, "utterance": it["text"]})
        if len(out) >= n:
            break
    return out


if __name__ == "__main__":
    s = split()
    for k, v in s.items():
        print(k, len(v), "PII", sum(i["label"] for i in v), "대화", sum(i["context"] is not None for i in v))
    print(s["test"][0])
