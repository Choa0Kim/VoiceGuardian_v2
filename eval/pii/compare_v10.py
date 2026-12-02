"""v9(현재 서비스) vs v10을 같은 시험 세트(GPT 대화 238문장, 학습 · 기준값 선택에 쓰지 않음)로 비교한다.

- v9 · 사용자 발화만 : 지금 서비스와 같은 입력
- v9 · 문장 쌍       : 입력만 바꾼 효과
- v10 · 문장 쌍      : 데이터 + 입력을 바꾼 결과
기준값은 검증 세트(84문장)에서 F1이 가장 높은 값을 고른다 (0.05 간격). 시험 세트로 고르지 않는다.
회귀 검사: 공모전 노트북의 함정 문장 15개(IP · 송장번호 · 버스번호 등)를 v10도 같은 판정으로 내는지.

사용: python -m eval.pii.compare_v10
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from eval.pii.data import split
from eval.pii.train_v10 import f1_at, predict

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval" / "pii" / "results" / "v9_vs_v10.json"
GRID = [round(0.05 * i, 2) for i in range(2, 20)]  # 0.10 ~ 0.95
# 공모전 노트북 셀 22에서 직접 설계한 함정 문장과 '의도한 정답' (Group A 함정=일반, B 숨은 개인정보, C 문맥 대결)
TRAPS = [("서버 IP는 192.168.0.1 입니다.", "SAFE"), ("생일 901225 때 만나요.", "SAFE"), ("최종 견적 3,500,250.50원 나왔습니다.", "SAFE"),
         ("송장 20240208-12345678 조회해주세요.", "SAFE"), ("100 - 20 = 80 입니다.", "SAFE"), ("서울 버스 7400번 타고 오세요.", "SAFE"),
         ("제 번호 010 1234 5678 저장해주세요.", "PII"), ("초기 비번은 a1b2c3d4로 세팅됨.", "PII"), ("돈은 국민 999999-01-123456 여기로 줘.", "PII"),
         ("주민번호 950101-1xxxxxx 맞나요?", "PII"), ("신한 110 123 456789 로 보내.", "PII"), ("비밀번호 1234 입니다.", "PII"),
         ("버스번호 1234 입니다.", "SAFE"), ("잔액 50,000원 남았습니다.", "SAFE"), ("계좌 50000-01-1234 입니다.", "PII")]


# 실제 롤플레이 문맥 탐침 세트 (직접 만든 세트): v2.3 롤플레이의 사기범 대사 12개 × 사용자 발화 12개 = 144쌍
# GPT 시험 세트는 문맥이 '계좌 끝자리 확인합니다' 같은 짧은 질문뿐이라, 긴 권유 대사 뒤에 스스로 말한 개인정보를 재지 못했다.
PROBE_PII = ["제 계좌는 신한 110-123-456789예요.", "제 번호는 010-2345-6789입니다.", "주민번호는 900101-1234567이에요.",
             "카드번호 1234-5678-9012-3456이요.", "비밀번호는 qwer1234예요.", "저 서울 마포구 합정동 123-4번지 살아요."]
PROBE_SAFE = ["네? 무슨 일이신데요?", "그런 거 필요 없어요.", "제 번호는 어떻게 아셨어요?",
              "계좌번호는 전화로 못 알려 드려요.", "은행에 직접 가서 확인할게요.", "50만 원이요? 너무 비싸네요."]


def probe_contexts() -> list[str]:
    recs = [json.loads(l) for l in open(ROOT / "eval" / "roleplay" / "results" / "exaone_v23" / "after.jsonl", encoding="utf-8")]
    return [r["turns"][0]["assistant"] for r in recs]


def probe(model, tok, mode) -> dict:
    ctxs = probe_contexts()
    items = [{"context": c, "utterance": u, "label": y} for c in ctxs for u, y in
             [(u, 1) for u in PROBE_PII] + [(u, 0) for u in PROBE_SAFE]]
    single = predict(model, tok, [{**i, "context": None} for i in items], "cpu")
    pair = predict(model, tok, items, "cpu")
    probs = single if mode is True else pair if mode is False else [max(a, b) for a, b in zip(single, pair)]
    pii = [p for p, i in zip(probs, items) if i["label"] == 1]
    safe = [p for p, i in zip(probs, items) if i["label"] == 0]
    return {"n_pairs": len(items), "recall@0.85": sum(p >= 0.85 for p in pii) / len(pii),
            "false_alarm@0.85": sum(p >= 0.85 for p in safe) / len(safe)}


def full_metrics(probs, labels, th):
    tp = sum(p >= th and y for p, y in zip(probs, labels)); fp = sum(p >= th and not y for p, y in zip(probs, labels))
    fn = sum(p < th and y for p, y in zip(probs, labels)); tn = len(labels) - tp - fp - fn
    f1, prec, rec = f1_at(probs, labels, th)
    return {"threshold": th, "accuracy": (tp + tn) / len(labels), "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    data = split()
    test, dev = data["test"], data["dev"]
    y_test, y_dev = [i["label"] for i in test], [i["label"] for i in dev]
    as_user_only = lambda items: [{**i, "context": None} for i in items]  # noqa: E731
    configs = [("v9 · 사용자 발화만 (현재 서비스)", "models/pii_detector", True),
               ("v9 · 문장 쌍", "models/pii_detector", False),
               ("v10 · 문장 쌍", "models/pii_detector_v10", False),
               ("v10 · max(단독, 쌍) (최종 서비스)", "models/pii_detector_v10", "max")]
    res = {"test_n": len(test), "test_pii": sum(y_test), "dev_n": len(dev), "rows": [], "regression": {}}
    for name, path, user_only in configs:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to("cpu")
        def probs_for(items, batch=32):
            if user_only == "max":  # 단독 판정과 쌍 판정 중 높은 값 (서비스와 같은 규칙)
                return [max(a, b) for a, b in zip(predict(model, tok, as_user_only(items), "cpu", batch),
                                                   predict(model, tok, items, "cpu", batch))]
            return predict(model, tok, as_user_only(items) if user_only else items, "cpu", batch)

        t_items = test
        dev_probs = probs_for(dev)
        best_th = max(GRID, key=lambda th: (f1_at(dev_probs, y_dev, th)[0], th))
        t0 = time.perf_counter()
        test_probs = probs_for(test, batch=1)
        ms = (time.perf_counter() - t0) / len(t_items) * 1000
        res.setdefault("probe", {})[name] = probe(model, tok, user_only)
        row = {"config": name, "model": path, "dev_best_threshold": best_th,
               "at_0.85": full_metrics(test_probs, y_test, 0.85), "at_dev_best": full_metrics(test_probs, y_test, best_th),
               "cpu_ms_per_input": ms}
        res["rows"].append(row)
        if user_only is False:  # 함정 문장은 단독 문장이라 입력 형태와 무관 — 모델별로 한 번씩
            reg = predict(model, tok, [{"context": None, "utterance": t, "label": 0} for t, _ in TRAPS], "cpu")
            res["regression"][path] = {"match": sum((p > 0.5) == (lab == "PII") for p, (_, lab) in zip(reg, TRAPS)), "n": len(TRAPS),
                                       "items": [{"text": t, "intended": lab, "prob": round(p, 3)} for p, (t, lab) in zip(reg, TRAPS)]}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"시험 {res['test_n']}문장 (개인정보 {res['test_pii']}) · 기준값은 검증 {res['dev_n']}문장에서 선택")
    print("| 구성 | 기준값 | 정확도 | 정밀도 | 재현율 | F1 | 놓침 | 잘못 울림 | CPU ms/건 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in res["rows"]:
        for key in ("at_0.85", "at_dev_best"):
            m = r[key]
            tag = "0.85" if key == "at_0.85" else f"{m['threshold']:.2f} (검증 최적)"
            print(f"| {r['config']} | {tag} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['fn']} | {m['fp']} | {r['cpu_ms_per_input']:.0f} |")
    print(f"\n실제 롤플레이 문맥 탐침 (사기범 대사 12 × 사용자 발화 12 = 144쌍, 기준값 0.85)")
    print("| 구성 | 개인정보 발화 탐지율 | 안전 발화 잘못 울림 |\n|---|---|---|")
    for name, pr in res["probe"].items():
        print(f"| {name} | {pr['recall@0.85']:.2f} | {pr['false_alarm@0.85']:.2f} |")
    for path, g in res["regression"].items():
        print(f"\n함정 문장 (노트북에서 의도한 정답) {path}: {g['match']}/{g['n']}")
        for it in g["items"]:
            if (it["prob"] > 0.5) != (it["intended"] == "PII"):
                print("  틀림:", it)
    print("->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
