"""개인정보 탐지 모델(KcELECTRA v9_hardcore) 재측정 — 학습에 쓰지 않은 GPT 794문장.

공모전 노트북의 0.971은 학습 생성기와 같은 분포(시험 문장의 약 절반이 학습 세트와 겹침)에서 잰 값이다.
여기서는 v9 학습에 쓰지 않은 GPT 대화 데이터(research/pii_2026-02/pii_학습데이터2.txt)로 다시 잰다.

입력 형태
  full : 원문 그대로 (A/B 대화 전체)
  user : 사용자(B) 발화만 이어 붙임 — 서비스에서 평가 에이전트는 사용자 한 마디만 본다 (대화가 아닌 문장은 그대로)

사용: python -m eval.pii.run_eval --model models/pii_detector
출력: eval/pii/results/heldout_gpt794.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research" / "pii_2026-02" / "pii_학습데이터2.txt"
OUT = ROOT / "eval" / "pii" / "results" / "heldout_gpt794.json"
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def load_items() -> list[dict]:
    """노트북 셀 0과 같은 방식으로 읽는다 (마크다운 펜스 제거 → JSON 객체 추출)."""
    content = DATA.read_text(encoding="utf-8")
    content = re.sub(r"```json\s*", "", content)
    content = re.sub(r"```\s*", "", content)
    items = []
    for raw in re.findall(r"\{.*?\}", content, re.DOTALL):
        try:
            o = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if "text" in o and "label" in o:
            items.append({"text": o["text"], "label": int(o["label"])})
    return items


def user_only(text: str) -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    b = [re.sub(r"^B\s*[:：]\s*", "", l) for l in lines if re.match(r"^B\s*[:：]", l)]
    return " ".join(b) if b else text


def metrics(probs: list[float], labels: list[int], th: float) -> dict:
    tp = sum(p >= th and y == 1 for p, y in zip(probs, labels))
    fp = sum(p >= th and y == 0 for p, y in zip(probs, labels))
    fn = sum(p < th and y == 1 for p, y in zip(probs, labels))
    tn = sum(p < th and y == 0 for p, y in zip(probs, labels))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"threshold": th, "accuracy": (tp + tn) / len(labels), "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/pii_detector")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model).eval()  # 서비스와 같이 CPU

    items = load_items()
    labels = [it["label"] for it in items]
    result = {"data": str(DATA.relative_to(ROOT)), "n": len(items), "n_pii": sum(labels), "n_safe": len(labels) - sum(labels),
              "n_dialogue": sum("\n" in it["text"] or it["text"].startswith("A:") for it in items),
              "model": a.model, "max_length": 128, "device": "cpu", "views": {}}

    for view, fn in (("full", lambda t: t), ("user", user_only)):
        texts = [fn(it["text"]) for it in items]
        probs, secs = [], []
        for t in texts:  # 서비스와 같이 한 문장씩 (지연 측정 겸)
            t0 = time.perf_counter()
            with torch.no_grad():
                p = F.softmax(model(**tok(t, return_tensors="pt", truncation=True, max_length=128)).logits, -1)[0][1].item()
            secs.append(time.perf_counter() - t0)
            probs.append(p)
        rows = [metrics(probs, labels, th) for th in THRESHOLDS]
        at = next(r for r in rows if r["threshold"] == 0.85)
        errors = sorted(
            [{"text": t, "label": y, "pii_prob": round(p, 4)} for t, y, p in zip(texts, labels, probs) if (p >= 0.85) != (y == 1)],
            key=lambda e: -abs(e["pii_prob"] - 0.85))
        result["views"][view] = {"by_threshold": rows, "at_0_85": at,
                                 "latency_ms": {"p50": statistics.median(secs) * 1000, "p95": sorted(secs)[int(0.95 * (len(secs) - 1))] * 1000},
                                 "prob_hist": {"<0.5": sum(p < 0.5 for p in probs), "0.5-0.85": sum(0.5 <= p < 0.85 for p in probs),
                                               ">=0.85": sum(p >= 0.85 for p in probs)},
                                 "errors_at_0_85": errors}
        print(f"\n[{view}] n={len(items)}  CPU 한 문장 p50 {result['views'][view]['latency_ms']['p50']:.0f}ms · p95 {result['views'][view]['latency_ms']['p95']:.0f}ms")
        print("| 기준값 | 정확도 | 정밀도 | 재현율 | F1 | 놓침(FN) | 잘못 울림(FP) |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['threshold']:.2f} | {r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['fn']} | {r['fp']} |")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
