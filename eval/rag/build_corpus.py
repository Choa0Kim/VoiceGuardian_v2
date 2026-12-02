"""평가용 기사 목록(corpus)을 만든다.

팀이 수집한 Data/news/*.json 3개 파일을 합쳐 URL 기준으로 중복을 없애고,
기사마다 안정적인 id(네이버 언론사코드-기사번호)를 붙인다.
팀 인덱스(Data/chroma_db)에 들어 있던 기사인지도 표시한다.

사용: python -m eval.rag.build_corpus
출력: eval/rag/data/corpus_base.jsonl
"""
from __future__ import annotations

import glob
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval" / "rag" / "data" / "corpus_base.jsonl"


def article_id(url: str) -> str:
    m = re.search(r"/article/(\d+)/(\d+)", url)
    return f"{m.group(1)}-{m.group(2)}" if m else url


def team_index_urls() -> set[str]:
    db = ROOT / "Data" / "chroma_db" / "chroma.sqlite3"
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    rows = con.execute("select string_value from embedding_metadata where key='url'")
    return {r[0] for r in rows}


def main() -> None:
    in_team = team_index_urls()
    seen: dict[str, dict] = {}
    for path in sorted(glob.glob(str(ROOT / "Data" / "news" / "*.json"))):
        for a in json.load(open(path, encoding="utf-8")):
            url = a["url"]
            if url in seen:
                continue
            seen[url] = {
                "id": article_id(url),
                "title": a.get("title", ""),
                "date": a.get("date", ""),
                "url": url,
                "body": a.get("body", ""),
                "source_file": Path(path).name,
                "in_team_index": url in in_team,
            }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for doc in seen.values():
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    team30 = OUT.with_name("corpus_team30.jsonl")
    with open(team30, "w", encoding="utf-8") as f:
        for doc in seen.values():
            if doc["in_team_index"]:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"기사 {len(seen)}건 저장 (팀 인덱스 포함 {sum(d['in_team_index'] for d in seen.values())}건) -> {OUT}")
    print(f"팀 인덱스와 같은 30건 -> {team30}")


if __name__ == "__main__":
    main()
