# LLM 설정 유틸리티
# 에이전트별 LLM 인스턴스 관리 (싱글톤 패턴)
#
# [개인 리팩토링 2026.12] LLM_PROVIDER로 공급자를 고른다.
#   - anthropic (팀 원래 설정): ChatAnthropic, ANTHROPIC_API_KEY 필요
#   - ollama: 로컬 Ollama(기본 qwen2.5:7b). API 키 없이 돌아가며, 대화 내용이 밖으로 나가지 않는다.
# 에이전트 코드는 get_*_llm() 이름을 그대로 쓰므로 고칠 필요가 없다.

import logging
import os

from langchain_core.language_models.chat_models import BaseChatModel

from ..config import (
    MASTER_MODEL,
    ROLEPLAY_MODEL,
    EVALUATION_MODEL,
    GUARDIAN_MODEL,
    SUMMARY_MODEL,
    MASTER_TEMPERATURE,
    ROLEPLAY_TEMPERATURE,
    EVALUATION_TEMPERATURE,
    GUARDIAN_TEMPERATURE,
    SUMMARY_TEMPERATURE,
    MASTER_MAX_TOKENS,
    ROLEPLAY_MAX_TOKENS,
    EVALUATION_MAX_TOKENS,
    GUARDIAN_MAX_TOKENS,
    SUMMARY_MAX_TOKENS,
    LANGCHAIN_API_KEY,
    LANGCHAIN_TRACING_V2,
    LANGCHAIN_PROJECT,
    LANGCHAIN_ENDPOINT,
)

logger = logging.getLogger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "exaone3.5:7.8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))

_instances: dict[str, BaseChatModel] = {}


def _check_api_key() -> str:
    """API 키 확인 (anthropic 공급자일 때만)"""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY 환경변수가 설정되지 않았습니다. "
            ".env 파일에 설정하거나 LLM_PROVIDER=ollama 로 로컬 모델을 사용하세요."
        )
    return api_key


def _make(model: str, temperature: float, max_tokens: int, **kwargs) -> BaseChatModel:
    if LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, max_tokens=max_tokens,
                             api_key=_check_api_key(), timeout=LLM_TIMEOUT, max_retries=2, **kwargs)
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=temperature,
                          num_predict=max_tokens, client_kwargs={"timeout": LLM_TIMEOUT}, **kwargs)
    raise ValueError(f"지원하지 않는 LLM_PROVIDER: {LLM_PROVIDER} (anthropic | ollama)")


def _get(role: str, model: str, temperature: float, max_tokens: int) -> BaseChatModel:
    if role not in _instances:
        _instances[role] = _make(model, temperature, max_tokens)
        logger.info("LLM 생성: role=%s provider=%s model=%s", role, LLM_PROVIDER,
                    OLLAMA_MODEL if LLM_PROVIDER == "ollama" else model)
    return _instances[role]


def configure_langsmith_tracing() -> None:
    """LangSmith 트레이싱 설정 (API 키가 있을 때만 활성화)"""
    if not LANGCHAIN_API_KEY:
        return

    os.environ.setdefault("LANGCHAIN_API_KEY", LANGCHAIN_API_KEY)
    os.environ.setdefault("LANGCHAIN_PROJECT", LANGCHAIN_PROJECT)
    os.environ.setdefault("LANGCHAIN_ENDPOINT", LANGCHAIN_ENDPOINT)
    os.environ.setdefault(
        "LANGCHAIN_TRACING_V2",
        "true" if LANGCHAIN_TRACING_V2 else "false",
    )


def get_master_llm() -> BaseChatModel:
    """Master Agent용 LLM — 상황 분석 및 하위 에이전트 지시 생성 (temperature 0.3)"""
    return _get("master", MASTER_MODEL, MASTER_TEMPERATURE, MASTER_MAX_TOKENS)


def get_roleplay_llm() -> BaseChatModel:
    """Roleplaying Agent용 LLM — 사기범/담당자 대사 생성 (temperature 0.8)"""
    return _get("roleplay", ROLEPLAY_MODEL, ROLEPLAY_TEMPERATURE, ROLEPLAY_MAX_TOKENS)


def get_evaluation_llm() -> BaseChatModel:
    """Evaluator Agent용 LLM — 사용자 응답 평가 (temperature 0.0)"""
    return _get("evaluation", EVALUATION_MODEL, EVALUATION_TEMPERATURE, EVALUATION_MAX_TOKENS)


def get_guardian_llm() -> BaseChatModel:
    """Guardian Agent용 LLM — 교육 메시지 생성 (temperature 0.5)"""
    return _get("guardian", GUARDIAN_MODEL, GUARDIAN_TEMPERATURE, GUARDIAN_MAX_TOKENS)


def get_summary_llm() -> BaseChatModel:
    """메모리 요약용 LLM (temperature 0.0)"""
    return _get("summary", SUMMARY_MODEL, SUMMARY_TEMPERATURE, SUMMARY_MAX_TOKENS)


# ============================================================================
# 하위 호환용 함수 (기존 코드 지원)
# ============================================================================

def get_llm(
    model: str = "claude-sonnet-4-20250514",
    temperature: float = 0.7,
    max_tokens: int = 1024,
    **kwargs
) -> BaseChatModel:
    """범용 LLM 인스턴스 생성 (싱글톤 아님, 매번 새로 생성)"""
    return _make(model, temperature, max_tokens, **kwargs)


def get_llm_for_evaluation(**kwargs) -> BaseChatModel:
    """하위 호환: get_evaluation_llm() 사용 권장"""
    return get_evaluation_llm()


def get_llm_for_roleplay(**kwargs) -> BaseChatModel:
    """하위 호환: get_roleplay_llm() 사용 권장"""
    return get_roleplay_llm()
