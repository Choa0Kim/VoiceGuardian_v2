"""RAG 검색 평가: 같은 질문 24개로 여러 검색 방식을 비교한다.

판정 기준 (eval/rag/README.md):
  관련 기사 = 질문의 수법 유형이 labels의 types에 있고, has_method == 'Y' (사기 진행 방식이 나온 기사)

지표:
  hit@3   상위 3개 안에 관련 기사가 하나라도 있는 질문의 비율
  MRR@10  처음 나온 관련 기사의 순위 역수 평균 (상위 10개 안에 없으면 0)
  고유 사건 수  상위 3개가 서로 다른 사건(story_id)을 몇 개 담는지의 평균 (3이 최대)

사용:
  python -m eval.rag.run_eval --systems A B:jhgan/ko-sroberta-multitask C:BAAI/bge-m3
  시스템 표기:  A = 팀 인덱스 그대로 / B:<모델> = 팀과 같은 30건 · 기사 통째 /
               C:<모델> = 86건 · 청킹 · 중복 보도 묶기 / D:<모델> = C + 새로 모은 기사
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval" / "rag" / "data"
RESULTS = ROOT / "eval" / "rag" / "results"
CACHE = ROOT / "eval" / ".cache"

CORPUS = {"B": DATA / "corpus_team30.jsonl", "C": DATA / "corpus_base.jsonl", "D": DATA / "corpus_full.jsonl"}


def load_labels(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {r["id"]: {"types": {t for t in r["types"].split(";") if t}, "has_method": r["has_method"].strip().upper(),
                      "story_id": r["story_id"]} for r in rows}


def relevant(label: dict | None, qtype: str) -> bool:
    return bool(label) and qtype in label["types"] and label["has_method"] == "Y"


# ---------------------------------------------------------------- 시스템별 검색기
def retriever_A():
    """팀 인덱스(Data/chroma_db)를 복사본으로 열어, 팀 코드와 같은 방식(query_texts, 기본 임베딩)으로 검색."""
    import chromadb
    from eval.rag.build_corpus import article_id

    src, dst = ROOT / "Data" / "chroma_db", CACHE / "chroma_team_copy"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)  # 원본 파일을 건드리지 않기 위해 복사본 사용
    col = chromadb.PersistentClient(path=str(dst)).get_collection("MK_NEWS_VECTOR")

    def run(query: str, k: int) -> list[str]:
        res = col.query(query_texts=[query], n_results=min(k, col.count()), include=["metadatas"])
        return [article_id(m["url"]) for m in res["metadatas"][0]]
    return run


def retriever_v2(stage: str, model: str, rebuild: bool = False):
    from src.rag.index import build, collection_name
    from src.rag.search import _collection, search

    chunked = stage != "B"
    name = collection_name(str(CORPUS[stage]), model, chunked)
    try:
        if rebuild:
            raise LookupError
        _collection(name)  # 이미 만든 인덱스가 있으면 재사용
    except Exception:
        name = build(str(CORPUS[stage]), model, chunked=chunked)

    def run(query: str, k: int) -> list[str]:
        return [r["id"] for r in search(query, name, model, top_k=k, distinct_clusters=chunked)]
    return run


# ---------------------------------------------------------------- 평가
def evaluate(name: str, run, queries: list[dict], labels: dict[str, dict]) -> dict:
    per_q, unlabeled = [], set()
    t0 = time.perf_counter()
    for q in queries:
        top10 = run(q["query"], 10)
        unlabeled |= {a for a in top10[:3] if a not in labels}
        rels = [relevant(labels.get(a), q["type"]) for a in top10]
        rank = next((i + 1 for i, r in enumerate(rels) if r), None)
        stories = {labels[a]["story_id"] if a in labels else a for a in top10[:3]}
        per_q.append({"qid": q["qid"], "type": q["type"], "style": q["style"], "query": q["query"],
                      "top3": top10[:3], "hit3": any(rels[:3]), "rr10": 1 / rank if rank else 0.0,
                      "unique_stories3": len(stories)})
    elapsed = time.perf_counter() - t0

    def agg(rows):
        n = len(rows)
        return {"n": n, "hit3": sum(r["hit3"] for r in rows) / n, "mrr10": sum(r["rr10"] for r in rows) / n,
                "unique_stories3": sum(r["unique_stories3"] for r in rows) / n}

    by_type = defaultdict(list)
    for r in per_q:
        by_type[r["type"]].append(r)
    return {"system": name, "overall": agg(per_q), "by_type": {t: agg(v) for t, v in by_type.items()},
            "by_style": {s: agg([r for r in per_q if r["style"] == s]) for s in ("topic", "situation")},
            "unlabeled_in_top3": sorted(unlabeled), "seconds_per_query": elapsed / len(per_q), "per_query": per_q}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--labels", default=None, help="기본: labels.csv(검수본)가 있으면 그것, 없으면 labels_draft.csv")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--rebuild", action="store_true", help="인덱스를 새로 만든다 (청킹·묶음 코드를 바꿨을 때)")
    a = ap.parse_args()

    labels_path = Path(a.labels) if a.labels else (DATA / "labels.csv" if (DATA / "labels.csv").exists() else DATA / "labels_draft.csv")
    labels = load_labels(labels_path)
    queries = [json.loads(l) for l in open(DATA / "queries.jsonl", encoding="utf-8") if l.strip()]

    results = []
    for spec in a.systems:
        stage, _, model = spec.partition(":")
        run = retriever_A() if stage == "A" else retriever_v2(stage, model, rebuild=a.rebuild)
        results.append(evaluate(spec, run, queries, labels))

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{a.tag}.json"
    json.dump({"labels": labels_path.name, "n_queries": len(queries), "results": results},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    types = ["INST", "CARD", "LOAN", "FAMILY", "SMISH", "INVEST"]
    print(f"\n판정 라벨: {labels_path.name} · 질문 {len(queries)}개 · 결과 {out.relative_to(ROOT)}")
    print("| 시스템 | hit@3 | MRR@10 | 상위3 고유 사건 | " + " | ".join(f"{t} hit@3" for t in types) + " |")
    print("|---|---|---|---|" + "---|" * len(types))
    for r in results:
        o = r["overall"]
        cells = " | ".join(f"{r['by_type'][t]['hit3']:.2f}" for t in types)
        print(f"| {r['system']} | {o['hit3']:.2f} | {o['mrr10']:.2f} | {o['unique_stories3']:.2f} | {cells} |")
        if r["unlabeled_in_top3"]:
            print(f"   (라벨 없는 기사 {len(r['unlabeled_in_top3'])}건이 상위 3개에 등장 — 판정 필요)")


if __name__ == "__main__":
    main()
