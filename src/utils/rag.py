# RAG 컨텍스트 빌드 공통 유틸리티
# 에이전트에서 중복되던 search → format 로직을 한곳에 통합

import logging

from ..tools.voice_phishing_rag import search_voice_phishing_cases, format_rag_result_for_llm

logger = logging.getLogger(__name__)


def build_scenario_context(
    scenario_topic: str,
    *,
    existing_context: str = "",
    top_k: int = 3,
) -> str:
    """
    RAG에서 시나리오 관련 뉴스 사례를 검색하고 포맷된 컨텍스트를 반환합니다.

    이미 생성된 컨텍스트(`existing_context`)가 있으면 그대로 재사용합니다.

    Args:
        scenario_topic: 검색 쿼리 (시나리오 주제)
        existing_context: 이전에 생성해 둔 컨텍스트 (있으면 우선 사용)
        top_k: 검색 결과 수

    Returns:
        포맷된 뉴스 컨텍스트 문자열. 실패/빈 주제 시 빈 문자열.
    """
    if existing_context:
        return existing_context

    query = scenario_topic or "보이스피싱 최신 수법"
    try:
        results = search_voice_phishing_cases(query=query, top_k=top_k)
        return format_rag_result_for_llm(results)
    except Exception as e:
        logger.warning("RAG 검색 실패 (query=%s): %s", query, e)
        return ""
