"""기사 본문 정제와 청킹."""
from __future__ import annotations

import re

# 네이버 뉴스 본문 앞뒤에 붙는 바이라인·저작권 문구
_BYLINE = re.compile(r"^\s*[\[\(【][^\]\)】]{1,40}[\]\)】]\s*([가-힣]{2,4}\s*(기자|특파원|앵커)\s*=?)?")
_REPORTER = re.compile(r"[가-힣]{2,4}\s*기자\s*=\s*")
_TAIL = re.compile(r"(무단\s*전재|재배포\s*금지|ⓒ|©|Copyright|저작권자).*$", re.IGNORECASE)
_EMAIL = re.compile(r"\S+@\S+\.\S+|이메일\s*:\s*\S*")
_URL = re.compile(r"https?://\S+")
# 기사 끝 제보 · 구독 안내, 사진 설명 ('◀ 앵커 ▶' 같은 방송 기사 표기는 본문이라 건드리지 않는다)
_PROMO = re.compile(r"※[^※]{0,40}(제보|구독|문의|무단).*$|\[(사진|그래픽|영상)[^\]]*\]")
# 문장 끝: '다.', '요.', '?', '!' 뒤 (크롤링 과정에서 줄바꿈과 공백이 사라진 경우도 처리)
_SENT_END = re.compile(r"(?<=[다요죠음함]\.)|(?<=[?!])")


def clean_body(body: str) -> str:
    text = _BYLINE.sub("", body or "")
    text = _REPORTER.sub("", text)
    text = _EMAIL.sub("", text)
    text = _URL.sub("", text)
    text = _PROMO.sub("", text)
    text = _TAIL.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_END.split(text) if s and s.strip()]


def chunk_article(title: str, body: str, max_chars: int = 350, overlap: int = 1) -> list[str]:
    """문장을 max_chars 안에서 묶고, 앞 청크의 마지막 문장을 overlap개 겹친다.

    청크마다 제목을 앞에 붙여, 본문 일부만 있어도 무슨 기사인지 알 수 있게 한다.
    """
    sents = split_sentences(clean_body(body))
    if not sents:
        return [title]
    chunks: list[list[str]] = []
    cur: list[str] = []
    for s in sents:
        if cur and sum(len(x) for x in cur) + len(s) > max_chars:
            chunks.append(cur)
            cur = cur[-overlap:] if overlap else []
        cur.append(s)
    if cur:
        chunks.append(cur)
    return [f"{title}\n{' '.join(c)}" for c in chunks]
