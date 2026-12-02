"""RAG v2 검색: 청크 단위로 찾고, 기사 · 사건 단위로 묶어 서로 다른 사건 top_k개를 돌려준다.

반환 형식은 팀 버전 search_voice_phishing_cases()와 같게 맞춰, 에이전트 코드를 거의 그대로 쓸 수 있게 한다.
'content'에는 기사 앞 500자 대신 질문과 가장 가까운 청크(수법이 나온 부분)를 담는다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .index import DEFAULT_DB, embed

_clients: dict = {}


def _collection(name: str, db_path: Path = DEFAULT_DB):
    import chromadb

    key = str(db_path)
    if key not in _clients:
        _clients[key] = chromadb.PersistentClient(path=key)
    return _clients[key].get_collection(name)


def search(query: str, collection: str, model: str, top_k: int = 3,
           exclude_articles: set[str] | None = None, distinct_clusters: bool = True,
           n_candidates: int = 40) -> list[dict[str, Any]]:
    col = _collection(collection)
    qv = embed(model, [query])[0].tolist()
    res = col.query(query_embeddings=[qv], n_results=min(n_candidates, col.count()),
                    include=["documents", "metadatas", "distances"])
    out: list[dict[str, Any]] = []
    seen_articles: set[str] = set(exclude_articles or ())
    seen_clusters: set[str] = set()
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        aid, cid = meta["article_id"], meta.get("cluster_id", meta["article_id"])
        if aid in seen_articles or (distinct_clusters and cid in seen_clusters):
            continue
        seen_articles.add(aid)
        seen_clusters.add(cid)
        out.append({
            "id": aid, "title": meta["title"], "content": doc.split("\n", 1)[-1],
            "source": "네이버 뉴스", "url": meta["url"], "date": meta["published_at"],
            "category": None, "original_id": aid, "cluster_id": cid, "score": float(dist),
        })
        if len(out) >= top_k:
            break
    return out
