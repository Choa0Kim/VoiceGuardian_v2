"""수법 유형별 키워드로 네이버 뉴스 기사를 모은다 (개인 리팩토링, 2026.12).

팀 수집기(naver_to_BS_article.py)는 '보이스피싱' 한 키워드로만 모아서,
카드사 · 기관 사칭 · 대출 · 택배 같은 유형의 기사가 0건이었다.
여기서는 6개 유형마다 키워드를 정해 모으고, 기존 기사와 URL이 겹치면 뺀다.
링크 수집 · 본문 파싱은 팀 함수를 그대로 쓴다.

사용: python -m src.collect_news.collect_by_type --per-keyword 8
출력: Data/news/v2/<유형>.json, eval/rag/data/corpus_full.jsonl (기존 86건 + 새 기사)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .naver_to_BS_article import collect_link_with_naver_API, load_info, news_crawling

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Data" / "news" / "v2"

KEYWORDS: dict[str, list[str]] = {
    "INST": ["검찰 사칭 보이스피싱", "금감원 사칭 보이스피싱", "셀프감금 보이스피싱"],
    "CARD": ["카드 배송 사칭 보이스피싱", "카드사 사칭 보이스피싱", "해외결제 문자 피싱"],
    "LOAN": ["대환대출 보이스피싱", "저금리 대출 빙자 사기"],
    "FAMILY": ["자녀 납치 빙자 보이스피싱", "메신저피싱 가족 사칭"],
    "SMISH": ["택배 문자 스미싱", "부고 청첩장 스미싱"],
    "INVEST": ["투자 리딩방 사기", "금 직거래 보이스피싱"],
}


HUB_URL = "https://naverapihub.apigw.ntruss.com/search/v1/news"


def collect_links_hub(keyword: str, count: int) -> list[str]:
    """NAVER API HUB(네이버 클라우드) 뉴스 검색으로 네이버 뉴스 링크를 모은다.

    2026년 하반기부터 NAVER Developers에서 검색 API를 새로 신청할 수 없어 API HUB 경로를 추가했다.
    """
    import os
    import time

    import requests

    headers = {"X-NCP-APIGW-API-KEY-ID": os.environ["NCP_API_KEY_ID"],
               "X-NCP-APIGW-API-KEY": os.environ["NCP_API_KEY"]}
    links: list[str] = []
    for start in range(1, 1000, 100):
        params = {"query": keyword, "display": 100, "start": start, "sort": "sim", "format": "json"}
        for attempt in range(4):  # 네트워크가 불안정할 때를 대비한 재시도
            try:
                r = requests.get(HUB_URL, headers=headers, timeout=40, params=params)
                r.raise_for_status()
                break
            except (requests.ConnectionError, requests.Timeout) as e:
                print(f"  API 재시도 {attempt + 1}: {e.__class__.__name__}")
                time.sleep(3 * (attempt + 1))
        else:
            print(f"  [{keyword}] API 호출 실패 — 이 키워드는 건너뜀")
            return links
        items = r.json().get("items", [])
        if not items:
            break
        links += [it["link"] for it in items if "n.news.naver.com" in it.get("link", "")]
        if len(links) >= count:
            break
        time.sleep(0.3)
    return links[:count]


def main() -> None:
    import os

    from dotenv import load_dotenv

    from eval.rag.build_corpus import article_id

    ap = argparse.ArgumentParser()
    ap.add_argument("--per-keyword", type=int, default=8)
    a = ap.parse_args()

    load_dotenv()
    use_hub = bool(os.getenv("NCP_API_KEY_ID") and os.getenv("NCP_API_KEY"))
    headers = {} if use_hub else load_info()
    if not use_hub and not headers:
        raise SystemExit(".env에 NCP_API_KEY_ID / NCP_API_KEY (API HUB) 또는 NAVER_CLIENT_ID / NAVER_CLIENT_SECRET이 필요합니다.")

    base_path = ROOT / "eval" / "rag" / "data" / "corpus_base.jsonl"
    base = [json.loads(l) for l in open(base_path, encoding="utf-8") if l.strip()]
    seen = {d["url"] for d in base}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    new_docs: list[dict] = []
    for type_code, keywords in KEYWORDS.items():
        collected = []
        for kw in keywords:
            found = (collect_links_hub(kw, a.per_keyword * 2) if use_hub
                     else collect_link_with_naver_API(kw, headers, news_count=a.per_keyword * 2))
            links = [u for u in found if u not in seen]
            arts = news_crawling(links, target_count=a.per_keyword)
            for art in arts:
                if art["url"] in seen:
                    continue
                seen.add(art["url"])
                art["keyword"] = kw
                collected.append(art)
        json.dump(collected, open(OUT_DIR / f"{type_code}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        for art in collected:
            new_docs.append({"id": article_id(art["url"]), "title": art["title"], "date": art["date"],
                             "url": art["url"], "body": art["body"], "source_file": f"v2/{type_code}.json",
                             "in_team_index": False, "collect_keyword": art["keyword"]})
        print(f"[{type_code}] 새 기사 {len(collected)}건")

    full = ROOT / "eval" / "rag" / "data" / "corpus_full.jsonl"
    with open(full, "w", encoding="utf-8") as f:
        for d in base + new_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"기존 {len(base)}건 + 새 {len(new_docs)}건 = {len(base) + len(new_docs)}건 -> {full}")


if __name__ == "__main__":
    main()
