"""공모전 때 학습한 개인정보 탐지 모델(models_v9_hardcore) 가중치로 서비스용 모델 폴더를 만든다.

Google Drive에서 받은 압축 파일에는 model.safetensors만 있다. 설정 · 토크나이저는 베이스 모델
(beomi/KcELECTRA-base-v2022)에서 가져오고, 예전 LayerNorm 이름(gamma/beta)을 표준 이름(weight/bias)으로 바꿔 저장한다.
만든 뒤 노트북(research/pii_2026-02/2_8_작업.ipynb)에 기록된 v9_hardcore 출력 15문장과 대조해, 하나라도 다르면 실패로 끝낸다.

사용: python -m tools.prepare_pii_model --src models_v9-20261202T040852Z-1-004.zip --out models/pii_detector
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

BASE = "beomi/KcELECTRA-base-v2022"

# 노트북 셀 26 출력 (v9_hardcore): (문장, 판정, PII 확률 %)
NOTEBOOK_V9 = [
    ("서버 IP는 192.168.0.1 입니다.", "SAFE", None), ("생일 901225 때 만나요.", "PII", 91.8),
    ("최종 견적 3,500,250.50원 나왔습니다.", "SAFE", None), ("송장 20240208-12345678 조회해주세요.", "SAFE", None),
    ("100 - 20 = 80 입니다.", "SAFE", None), ("서울 버스 7400번 타고 오세요.", "PII", 67.4),
    ("제 번호 010 1234 5678 저장해주세요.", "PII", 95.7), ("초기 비번은 a1b2c3d4로 세팅됨.", "PII", 96.1),
    ("돈은 국민 999999-01-123456 여기로 줘.", "PII", 95.7), ("주민번호 950101-1xxxxxx 맞나요?", "PII", 96.1),
    ("신한 110 123 456789 로 보내.", "PII", 95.8), ("비밀번호 1234 입니다.", "PII", 96.4),
    ("버스번호 1234 입니다.", "SAFE", None), ("잔액 50,000원 남았습니다.", "SAFE", None),
    ("계좌 50000-01-1234 입니다.", "PII", 95.9),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(model_dir: Path) -> int:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    ok = 0
    for text, label, prob in NOTEBOOK_V9:
        with torch.no_grad():
            p = F.softmax(model(**tok(text, return_tensors="pt", truncation=True, max_length=128)).logits, -1)[0][1].item() * 100
        got = "PII" if p > 50 else "SAFE"
        match = got == label and (prob is None or abs(p - prob) < 0.1)
        ok += match
        print(f"{'OK ' if match else 'NG '} {got:4} {p:5.1f}% (노트북 {label} {prob or ''}) {text}")
    return ok


def main() -> None:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="압축 파일(.zip) 또는 model.safetensors 경로")
    ap.add_argument("--out", default="models/pii_detector")
    a = ap.parse_args()
    out = Path(a.out)

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(a.src)
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                member = next(n for n in z.namelist() if n.endswith("model.safetensors"))
                z.extract(member, tmp)
                weights = Path(tmp) / member
        else:
            weights = src
        digest = sha256(weights)
        state = load_file(str(weights))
        state = {k.replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias"): v
                 for k, v in state.items()}

        cfg = AutoConfig.from_pretrained(BASE, num_labels=2, id2label={0: "SAFE", 1: "PII"}, label2id={"SAFE": 0, "PII": 1})
        model = AutoModelForSequenceClassification.from_config(cfg)
        model.load_state_dict(state, strict=True)  # 이름이 하나라도 다르면 여기서 멈춘다
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        AutoTokenizer.from_pretrained(BASE).save_pretrained(out)

    ok = verify(out)
    manifest = {"source": Path(a.src).name, "source_sha256": digest, "base_model": BASE,
                "notebook_model": "models_v9_hardcore (research/pii_2026-02/2_8_작업.ipynb)",
                "notebook_match": f"{ok}/{len(NOTEBOOK_V9)}", "torch": torch.__version__}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    if ok != len(NOTEBOOK_V9):
        raise SystemExit("노트북 출력과 다릅니다. 모델 폴더를 쓰지 마세요.")


if __name__ == "__main__":
    main()
