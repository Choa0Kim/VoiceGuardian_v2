"""개인정보 탐지 v10: v9_hardcore에서 이어 학습한다.

바꾼 것 (v9 재측정에서 찾은 원인 두 가지)
1. 학습 데이터: 생성기 단독 문장만 → GPT 대화 학습 분할(주소 · 부분 정보 · 대화체) + 생성기 문장 일부(숫자 함정 유지)
2. 입력: 사용자 한 마디만 → (직전 사기범 발화, 사용자 발화) 문장 쌍. 길면 사기범 발화 쪽만 자른다.

사용: python -m eval.pii.train_v10 --base models/pii_detector --out models/pii_detector_v10
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from eval.pii.data import generator_sentences, split

HP = {"epochs": 3, "lr": 2e-5, "batch_size": 16, "max_length": 128, "warmup_ratio": 0.1, "weight_decay": 0.01,
      "gpt_oversample": 2, "generator_n": 1000, "seed": 42}


def encode(tok, items: list[dict]) -> list[dict]:
    out = []
    for it in items:
        if it["context"]:
            enc = tok(it["context"], it["utterance"], truncation="only_first", max_length=HP["max_length"])
        else:
            enc = tok(it["utterance"], truncation=True, max_length=HP["max_length"])
        enc["labels"] = it["label"]
        out.append(dict(enc))
    return out


def predict(model, tok, items: list[dict], device: str, batch: int = 32) -> list[float]:
    import torch
    import torch.nn.functional as F

    model.eval()
    probs = []
    for i in range(0, len(items), batch):
        chunk = encode(tok, items[i:i + batch])
        for c in chunk:
            c.pop("labels")
        b = tok.pad(chunk, return_tensors="pt").to(device)
        with torch.no_grad():
            probs += F.softmax(model(**b).logits, -1)[:, 1].tolist()
    return probs


def f1_at(probs, labels, th):
    tp = sum(p >= th and y for p, y in zip(probs, labels))
    fp = sum(p >= th and not y for p, y in zip(probs, labels))
    fn = sum(p < th and y for p, y in zip(probs, labels))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return (2 * prec * rec / (prec + rec) if prec + rec else 0.0), prec, rec


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/pii_detector")
    ap.add_argument("--out", default="models/pii_detector_v10")
    a = ap.parse_args()
    random.seed(HP["seed"])
    torch.manual_seed(HP["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = split()
    train_items = data["train"] * HP["gpt_oversample"] + generator_sentences(HP["generator_n"])
    random.shuffle(train_items)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base).to(device)
    enc = encode(tok, train_items)

    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    steps = (len(enc) + HP["batch_size"] - 1) // HP["batch_size"] * HP["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(steps * HP["warmup_ratio"]), steps)
    dev_labels = [it["label"] for it in data["dev"]]
    log = []
    for ep in range(HP["epochs"]):
        model.train()
        random.shuffle(enc)
        total = 0.0
        for i in range(0, len(enc), HP["batch_size"]):
            b = tok.pad(enc[i:i + HP["batch_size"]], return_tensors="pt").to(device)
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item()
        dev_probs = predict(model, tok, data["dev"], device)
        f1, p, r = f1_at(dev_probs, dev_labels, 0.5)
        log.append({"epoch": ep + 1, "train_loss": total / (len(enc) / HP["batch_size"]), "dev_f1@0.5": f1, "dev_precision": p, "dev_recall": r})
        print(log[-1])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "MANIFEST.json").write_text(json.dumps({
        "base": a.base, "notebook_base_model": "models_v9_hardcore", "hyperparams": HP,
        "train": {"gpt_train": len(data["train"]), "gpt_oversample": HP["gpt_oversample"], "generator": HP["generator_n"]},
        "dev": len(data["dev"]), "test_held_out": len(data["test"]), "log": log, "device": device,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
