# ============================================================================
# PII 탐지 모델 — beomi/KcELECTRA-base-v2022 파인튜닝 (CPU 전용)
# ============================================================================
# 이진 분류: label 0 = Safe (일반), label 1 = PII (개인정보)
#
# 지원하는 모델 경로 형식:
#   1) 디렉토리  — from_pretrained 형식 (config.json + model weights + tokenizer)
#   2) .pt 파일  — state_dict 또는 full model 체크포인트
#      → 베이스 아키텍처(PII_BASE_MODEL)를 Hub에서 받아 가중치만 덮어씌움
#
# ※ 모든 판정은 KcELECTRA 모델의 확률 출력이 유일한 기준입니다.
#   정규식(_label_pii_types)은 모델이 PII로 판정한 이후
#   Guardian 에이전트에 전달할 '유형 라벨'을 보조적으로 붙이는 용도입니다.
# ============================================================================

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import NamedTuple

from ..config import PII_MODEL_PATH, PII_BASE_MODEL, PII_THRESHOLD, PII_USE_CONTEXT

logger = logging.getLogger(__name__)


# ============================================================================
# 결과 타입
# ============================================================================

class PIIResult(NamedTuple):
    """PII 탐지 결과"""
    is_pii: bool              # 개인정보 포함 여부  (모델 판정)
    confidence: float         # PII 확률 0.0 ~ 1.0 (모델 출력)
    detected_info: list[str]  # 감지된 PII 유형 라벨 (보조 정규식)


# ============================================================================
# 싱글톤 모델 로딩 (CPU 전용)
# ============================================================================

_model = None
_tokenizer = None
_device = None
_model_available: bool | None = None  # None=미확인, True/False=확인 완료


def _load_from_directory(model_dir: str) -> tuple:
    """from_pretrained 디렉토리에서 모델/토크나이저를 로드합니다."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    # 토크나이저: 디렉토리에 있으면 거기서, 없으면 Hub에서 로드
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
    except OSError:
        logger.info("토크나이저가 체크포인트에 없음 — Hub에서 로드: %s", PII_BASE_MODEL)
        tokenizer = AutoTokenizer.from_pretrained(PII_BASE_MODEL)

    return model, tokenizer


def _load_from_pt(pt_path: str) -> tuple:
    """
    .pt 파일에서 모델을 로드합니다.

    베이스 아키텍처(PII_BASE_MODEL)를 Hub에서 다운로드한 뒤,
    .pt 파일의 가중치를 적용합니다.

    지원 형식:
      - state_dict (OrderedDict)
      - 전체 체크포인트 dict {'model_state_dict': ...}
      - torch.save(model, path)로 저장된 전체 모델 객체
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    logger.info(".pt 파일 로드 중... 베이스 모델: %s", PII_BASE_MODEL)

    checkpoint = torch.load(pt_path, map_location=torch.device("cpu"), weights_only=False)

    # 토크나이저는 항상 Hub에서 (파인튜닝이 토크나이저를 변경하지 않으므로)
    tokenizer = AutoTokenizer.from_pretrained(PII_BASE_MODEL)

    # --- Case 1: torch.save(model, path) 로 저장된 전체 모델 객체 ---
    if hasattr(checkpoint, "eval") and hasattr(checkpoint, "forward"):
        logger.info(".pt → 전체 모델 객체 감지")
        return checkpoint, tokenizer

    # --- Case 2: 체크포인트 dict (Trainer 등) ---
    if isinstance(checkpoint, dict):
        # 가능한 key 이름들
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint:
                state_dict = checkpoint[key]
                logger.info(".pt → 체크포인트 dict (key='%s') 감지", key)
                break
        else:
            # key 없이 바로 state_dict인 경우
            # electra.* 또는 classifier.* 키가 있으면 state_dict로 간주
            sample_keys = list(checkpoint.keys())[:5]
            has_model_keys = any(
                k.startswith(("electra", "classifier", "bert", "encoder"))
                for k in checkpoint.keys()
            )
            if has_model_keys:
                state_dict = checkpoint
                logger.info(".pt → 직접 state_dict 감지 (샘플 키: %s)", sample_keys)
            else:
                # optimizer state나 기타 형식
                raise ValueError(
                    f".pt 파일에서 모델 가중치를 찾을 수 없습니다. "
                    f"파일 내 키: {sample_keys}... "
                    f"이 파일이 optimizer.pt라면 모델 가중치(pytorch_model.bin)가 별도로 필요합니다."
                )

        # 베이스 모델에 가중치 적용
        model = AutoModelForSequenceClassification.from_pretrained(
            PII_BASE_MODEL,
            num_labels=2,
        )
        model.load_state_dict(state_dict, strict=False)
        return model, tokenizer

    raise ValueError(f".pt 파일 형식을 인식할 수 없습니다: type={type(checkpoint)}")


def _load_model() -> bool:
    """KcELECTRA 모델을 싱글톤으로 로드합니다 (CPU). 성공 시 True."""
    global _model, _tokenizer, _device, _model_available

    if _model_available is not None:
        return _model_available

    # --- 의존성 확인 ---
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification  # noqa: F401
    except ImportError as e:
        logger.error("PII 모델 의존성 누락 (torch/transformers): %s", e)
        _model_available = False
        return False

    # --- 경로 확인 ---
    model_path = Path(PII_MODEL_PATH)
    if not model_path.exists():
        logger.warning("PII 모델 경로 없음: %s — LLM 폴백 전환", PII_MODEL_PATH)
        _model_available = False
        return False

    # --- 로드 방식 결정 ---
    try:
        _device = torch.device("cpu")

        if model_path.is_file() and model_path.suffix == ".pt":
            # .pt 단일 파일 → 베이스 모델 + state_dict
            model, tokenizer = _load_from_pt(str(model_path))
        elif model_path.is_dir():
            # 디렉토리 → from_pretrained
            model, tokenizer = _load_from_directory(str(model_path))
        else:
            logger.error("지원하지 않는 모델 경로 형식: %s", model_path)
            _model_available = False
            return False

        model.to(_device)
        model.eval()

        _model = model
        _tokenizer = tokenizer

        logger.info("KcELECTRA PII 모델 로딩 완료 (CPU)")
        _model_available = True
        return True

    except Exception as e:
        logger.error("PII 모델 로딩 실패: %s", e)
        _model_available = False
        return False


def is_model_available() -> bool:
    """PII 모델이 사용 가능한지 확인합니다."""
    if _model_available is None:
        _load_model()
    return bool(_model_available)


# ============================================================================
# 추론 (Inference) — CPU 전용
# ============================================================================

def detect_pii(text: str, threshold: float | None = None, context: str | None = None) -> PIIResult:
    """
    사용자 메시지에서 개인정보 포함 여부를 탐지합니다.

    KcELECTRA 파인튜닝 모델의 softmax 확률값이 유일한 판정 기준이며,
    threshold 이상이면 PII로 판정합니다.

    Args:
        text: 분석할 사용자 메시지
        threshold: PII 판정 임계값 (기본 config.PII_THRESHOLD = 0.85)

    Returns:
        PIIResult(is_pii, confidence, detected_info)

    Raises:
        RuntimeError: 모델이 사용 불가능한 경우
    """
    import torch
    import torch.nn.functional as F

    if not text or not text.strip():
        return PIIResult(is_pii=False, confidence=0.0, detected_info=[])

    if not _load_model():
        raise RuntimeError("KcELECTRA PII 모델 사용 불가")

    threshold = threshold or PII_THRESHOLD

    # --- 토크나이징 (inference_check_cpu.py 동일 방식) ---
    def _prob(inputs) -> float:
        with torch.no_grad():
            return F.softmax(_model(**inputs.to(_device)).logits, dim=-1)[0][1].item()   # label=1 (PII) 확률

    pii_prob: float = _prob(_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128))

    # [개인 리팩토링 2026.12] 문맥 입력: (직전 사기범 발화, 사용자 발화) 쌍도 판정해 둘 중 높은 값을 쓴다.
    # - 쌍 판정: "6672예요"처럼 질문과 합쳐야 개인정보가 되는 답변을 잡는다 (길면 사기범 발화 쪽만 자름)
    # - 단독 판정: 묻지 않았는데 스스로 말한 계좌번호처럼, 문맥과 상관없이 명백한 개인정보를 잡는다
    #   (쌍 판정만 쓰면 긴 권유 문맥 뒤의 계좌번호를 0.06으로 놓쳤다 — 실제 앱에서 발견)
    # 유형 라벨은 사용자 발화에서만 붙인다.
    if context and PII_USE_CONTEXT:
        pii_prob = max(pii_prob, _prob(_tokenizer(context, text, return_tensors="pt", truncation="only_first", max_length=128)))

    is_pii = pii_prob >= threshold

    # 모델이 PII로 판정한 경우에만, 유형 라벨을 보조적으로 부여
    detected_info = _label_pii_types(text) if is_pii else []

    logger.info(
        "PII 탐지 [KcELECTRA]: '%s%s' → %s (확신도 %.1f%%, 임계값 %.0f%%)",
        text[:40], "..." if len(text) > 40 else "",
        "PII" if is_pii else "Safe",
        pii_prob * 100,
        threshold * 100,
    )

    return PIIResult(is_pii=is_pii, confidence=pii_prob, detected_info=detected_info)


# ============================================================================
# PII 유형 라벨링 (보조)
# ============================================================================
# ※ 이 정규식은 PII 판정에 일절 관여하지 않습니다.
#    모델이 이미 PII로 확정한 텍스트에 대해,
#    Guardian 에이전트가 사용자에게 피드백할 때
#    "전화번호가 노출되었습니다" 같은 구체적 유형 안내를 위해 사용됩니다.
# ============================================================================

_PII_LABEL_PATTERNS: dict[str, str] = {
    "전화번호":    r"01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}",
    "주민등록번호": r"\d{6}[-\s]?[1-4]\d{6}|\d{6}[-\s]?[1-4][xX*]{5,6}",
    "계좌번호":    r"(?:계좌|입금|환불).*\d{2,6}[-\s]?\d{2,6}[-\s]?\d{2,8}",
    "카드번호":    r"\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}",
    "비밀번호":    r"(?:비밀번호|비번|패스워드|pw|password)[\s:는은]*\S+",
    "CVC/보안번호": r"(?:cvc|cvv|보안번호|보안\s*코드|3자리)[\s:는은]*\d{3,4}",
}


def _label_pii_types(text: str) -> list[str]:
    """
    모델이 PII로 판정한 텍스트에서 구체적 유형 라벨을 부여합니다.
    매칭되는 유형이 없으면 ["개인정보"]를 반환합니다.
    """
    found = [
        pii_type
        for pii_type, pattern in _PII_LABEL_PATTERNS.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]
    return found if found else ["개인정보"]
