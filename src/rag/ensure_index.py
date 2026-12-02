"""서비스 시작 전에 RAG v2 인덱스가 있는지 확인하고, 없으면 만든다 (Docker 시작 명령에서 호출)."""
from __future__ import annotations

import os

from .index import DEFAULT_DB, ROOT, build, collection_name

CORPUS = ROOT / "eval" / "rag" / "data" / "corpus_full.jsonl"
MODEL = os.getenv("RAG_V2_MODEL", "jhgan/ko-sroberta-multitask")


def main() -> None:
    import chromadb

    name = os.getenv("RAG_V2_COLLECTION", collection_name(str(CORPUS), MODEL, True))
    try:
        col = chromadb.PersistentClient(path=str(DEFAULT_DB)).get_collection(name)
        print(f"RAG v2 인덱스 있음: {name} (청크 {col.count()}개)")
    except Exception:
        print(f"RAG v2 인덱스 없음 → 생성: {name}")
        build(str(CORPUS), MODEL, chunked=True)


if __name__ == "__main__":
    main()
