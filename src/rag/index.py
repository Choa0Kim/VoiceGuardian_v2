"""기사 목록으로 Chroma 인덱스(v2)를 만든다.

- 기사를 청크로 나눠 저장하고, 메타데이터에 기사 id · 제목 · 날짜 · URL · 사건 묶음(cluster_id)을 넣는다.
- cluster_id: 같은 보도자료를 여러 언론사가 옮겨 쓴 기사를 하나로 묶는다.
  (기사 앞부분 임베딩의 코사인 유사도가 DUP_THRESHOLD 이상이면 같은 사건으로 본다)

사용: python -m src.rag.index --corpus eval/rag/data/corpus_base.jsonl --model jhgan/ko-sroberta-multitask
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from .text import chunk_article, clean_body

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # Chroma 사용 통계 전송 끄기

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = Path(os.getenv("CHROMA_V2_PATH", str(ROOT / "Data" / "chroma_v2")))
DUP_THRESHOLD = 0.85


def collection_name(corpus: str, model: str, chunked: bool) -> str:
    m = re.sub(r"[^a-zA-Z0-9]+", "-", model.split("/")[-1]).strip("-").lower()
    c = re.sub(r"[^a-zA-Z0-9]+", "-", Path(corpus).stem).strip("-").lower()
    return f"{c}--{m}--{'chunk' if chunked else 'whole'}"[:63]


_models: dict = {}


def _device() -> str:
    """EMBED_DEVICE=cpu|cuda|auto (기본 auto: GPU가 있으면 GPU).

    롤플레이 중에는 Ollama가 GPU 메모리를 쓰므로, 서비스 실행 시에는 EMBED_DEVICE=cpu로 둔다.
    """
    import os

    pref = os.getenv("EMBED_DEVICE", "auto")
    if pref != "auto":
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def get_encoder(model: str):
    from sentence_transformers import SentenceTransformer

    if model not in _models:
        _models[model] = SentenceTransformer(model, device=_device())
    return _models[model]


def embed(model: str, texts: list[str]) -> np.ndarray:
    enc = get_encoder(model)
    return np.asarray(enc.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False))


def cluster_articles(model: str, docs: list[dict], threshold: float = DUP_THRESHOLD) -> list[str]:
    """기사 앞부분(제목 + 본문 300자) 임베딩으로 중복 보도를 묶는다 (union-find)."""
    leads = [f"{d['title']}\n{clean_body(d['body'])[:300]}" for d in docs]
    vec = embed(model, leads)
    sim = vec @ vec.T
    parent = list(range(len(docs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            if sim[i, j] >= threshold:
                parent[find(j)] = find(i)
    return [docs[find(i)]["id"] for i in range(len(docs))]


def load_corpus(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build(corpus: str, model: str, chunked: bool = True, db_path: Path = DEFAULT_DB) -> str:
    import chromadb

    docs = load_corpus(corpus)
    clusters = cluster_articles(model, docs) if chunked else [d["id"] for d in docs]

    ids, texts, metas = [], [], []
    for d, cid in zip(docs, clusters):
        pieces = chunk_article(d["title"], d["body"]) if chunked else [d["body"]]
        for k, text in enumerate(pieces):
            ids.append(f"{d['id']}#{k}")
            texts.append(text)
            metas.append({
                "article_id": d["id"], "title": d["title"], "published_at": d["date"],
                "url": d["url"], "cluster_id": cid, "chunk": k,
            })

    client = chromadb.PersistentClient(path=str(db_path))
    name = collection_name(corpus, model, chunked)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine", "model": model})
    vecs = embed(model, texts)
    for s in range(0, len(ids), 100):
        col.add(ids=ids[s:s + 100], documents=texts[s:s + 100], metadatas=metas[s:s + 100],
                embeddings=vecs[s:s + 100].tolist())
    print(f"[{name}] 기사 {len(docs)}건 · 청크 {len(ids)}개 · 사건 묶음 {len(set(clusters))}개")
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--whole", action="store_true", help="청킹 없이 기사 전체를 문서 하나로")
    a = ap.parse_args()
    build(a.corpus, a.model, chunked=not a.whole)
