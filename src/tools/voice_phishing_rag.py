# 공용 RAG 도구: 보이스피싱·금융사기 뉴스 사례 검색
# Roleplaying, Guardian 등 여러 에이전트가 동일 도구 사용. RAG는 여기 한 곳에만 연결.

from __future__ import annotations

import logging
from typing import Any
from pathlib import Path

from ..config import CHROMA_DB_PATH, CHROMA_COLLECTION, CHROMA_TOP_K, CHROMA_EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# ============================================================================
# 싱글톤 캐시: 임베딩 함수 & 컬렉션을 앱 수명 동안 한 번만 생성
# ============================================================================
_cached_embedding_fn = None
_cached_collection = None


def _get_embedding_function():
    """SentenceTransformer 임베딩 함수를 싱글톤으로 반환"""
    global _cached_embedding_fn
    if _cached_embedding_fn is not None:
        logger.debug("임베딩 함수 캐시 히트 (재생성 안 함)")
        return _cached_embedding_fn

    try:
        from chromadb.utils import embedding_functions
    except ImportError:
        logger.error("chromadb 패키지를 찾을 수 없습니다.")
        return None

    model_name = CHROMA_EMBEDDING_MODEL
    logger.info("임베딩 모델 로딩 시작: %s", model_name)
    try:
        _cached_embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )
        logger.info("임베딩 모델 로딩 완료: %s", model_name)
        return _cached_embedding_fn
    except Exception as e:
        logger.error("임베딩 함수 생성 실패: %s", e)
        return None


def _get_chroma_collection():
    """ChromaDB 컬렉션 연결 (싱글톤, 없으면 None 반환)

    기존 DB가 default 임베딩으로 생성된 경우를 처리하기 위해:
    1차) embedding_function 없이 연결 (persisted default 사용)
    2차) 실패 시 명시적 SentenceTransformer로 재시도
    """
    global _cached_collection
    if _cached_collection is not None:
        logger.debug("ChromaDB 컬렉션 캐시 히트")
        return _cached_collection

    try:
        import chromadb
    except ImportError:
        logger.error("chromadb 패키지를 찾을 수 없습니다.")
        return None

    db_path = Path(CHROMA_DB_PATH)
    if not db_path.exists():
        logger.warning("ChromaDB 경로가 존재하지 않습니다: %s", db_path.resolve())
        return None

    try:
        client = chromadb.PersistentClient(path=str(db_path))
    except Exception as e:
        logger.error("ChromaDB 클라이언트 생성 실패: %s", e)
        return None

    # 1차: embedding_function 없이 연결 (persisted 설정을 그대로 사용)
    try:
        _cached_collection = client.get_collection(name=CHROMA_COLLECTION)
        doc_count = _cached_collection.count()
        logger.info(
            "ChromaDB 컬렉션 연결 성공 (persisted embedding): '%s' (문서 %d건, 경로: %s)",
            CHROMA_COLLECTION, doc_count, db_path.resolve(),
        )
        return _cached_collection
    except Exception as e1:
        logger.warning("persisted embedding으로 컬렉션 연결 실패, 명시적 임베딩으로 재시도: %s", e1)

    # 2차: 명시적 SentenceTransformer 임베딩으로 재시도
    embedding_fn = _get_embedding_function()
    if embedding_fn is None:
        return None

    try:
        _cached_collection = client.get_collection(
            name=CHROMA_COLLECTION,
            embedding_function=embedding_fn,
        )
        doc_count = _cached_collection.count()
        logger.info(
            "ChromaDB 컬렉션 연결 성공 (명시적 embedding): '%s' (문서 %d건, 경로: %s)",
            CHROMA_COLLECTION, doc_count, db_path.resolve(),
        )
        return _cached_collection
    except Exception as e2:
        logger.error("ChromaDB 컬렉션 연결 최종 실패: %s", e2)
        return None


def search_voice_phishing_cases(query: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """
    매일경제 뉴스 기반 보이스피싱·금융사기 사례를 검색합니다.
    Roleplaying(대사 생성), Guardian(위험 설명) 등에서 공통 사용.

    Args:
        query: 검색할 키워드/상황 설명 (예: "카드사 개인정보 유출", "정부 지원금")
        top_k: 반환할 문서 개수 (기본 CHROMA_TOP_K)

    Returns:
        list[dict]: 각 항목은 { id, title, content, source, url, date, category, original_id, score }
    """
    if not query:
        logger.warning("검색 쿼리가 비어있습니다.")
        return []

    logger.info("RAG 검색 시작 — 쿼리: '%s', top_k: %s", query, top_k or CHROMA_TOP_K)

    collection = _get_chroma_collection()
    if collection is None:
        logger.warning("ChromaDB 컬렉션 미연결 → 폴백 메시지 반환")
        return [
            {
                "id": "0",
                "title": "[RAG 미구축] 검색 결과는 데이터 수집·벡터 DB 구축 후 연동됩니다.",
                "content": "보이스피싱, 스미싱, 투자 사기 등 매일경제 뉴스 기반 사례가 여기에 채워집니다.",
                "source": "ChromaDB (미연결)",
                "url": "#",
                "date": None,
                "category": None,
                "original_id": None,
                "score": None,
            }
        ]

    k = top_k or CHROMA_TOP_K
    result = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    ids = result.get("ids", [[]])[0]

    logger.info("RAG 검색 완료 — %d건 반환", len(documents))

    output: list[dict[str, Any]] = []
    for i, doc in enumerate(documents):
        metadata = metadatas[i] if i < len(metadatas) else {}
        distance = distances[i] if i < len(distances) else None
        output.append(
            {
                "id": str(ids[i]) if i < len(ids) else str(i),
                "title": metadata.get("title") or metadata.get("headline") or "제목 없음",
                "content": metadata.get("full_content") or doc or "",
                "source": metadata.get("source") or "매일경제",
                "url": metadata.get("url"),
                "date": metadata.get("published_at") or metadata.get("date"),
                "category": metadata.get("category"),
                "original_id": metadata.get("original_id"),
                "score": None if distance is None else float(distance),
            }
        )

    return output


def format_rag_result_for_llm(results: list[dict[str, Any]]) -> str:
    """RAG 검색 결과를 LLM에 넘길 텍스트로 포맷. 에이전트 공통 사용."""
    if not results:
        return "검색 결과가 없습니다."

    formatted: list[str] = []
    for i, r in enumerate(results):
        title = r.get("title", "")
        date = r.get("date", "")
        url = r.get("url", "")
        content = r.get("content", "")
        
        header_parts = [p for p in [title, date] if p]
        header = " | ".join(header_parts)
        if url:
            header += f" (링크: {url})"
            
        formatted.append(f"[{i+1}] {header}\n{content[:500]}")
    return "\n\n".join(formatted)


# Anthropic tools 형식. Roleplaying/Guardian 등에서 동일 스키마 사용
RAG_TOOL_DEFINITION = {
    "name": "search_voice_phishing_cases",
    "description": "매일경제 뉴스에 보도된 보이스피싱·금융사기 사례를 검색합니다. 대사/설명 생성 전에 이 도구로 최신 수법을 참고하세요.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "검색 키워드 또는 상황 설명 (예: 카드사 개인정보 유출, 정부 지원금 사기)",
            },
            "top_k": {
                "type": "integer",
                "description": "가져올 문서 개수",
                "default": 3,
            },
        },
        "required": ["query"],
    },
}
