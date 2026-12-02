"""VoiceGuardian MCP 서버 (개인 리팩토링, 2026.12).

롤플레이 · 가디언이 쓰는 RAG v2 검색을 MCP 도구로 내보낸다.
Claude Code · Claude Desktop 같은 MCP 클라이언트가 "요즘 카드사 사칭은 어떻게 하나?" 같은 질문에
실제 보도 기사 문단과 출처 링크를 근거로 답할 수 있다.

실행(stdio): python -m src.mcp_server
등록 예시: 저장소의 .mcp.json 참고
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

os.environ.setdefault("EMBED_DEVICE", "cpu")
ROOT = Path(__file__).resolve().parents[1]
COLLECTION = os.getenv("RAG_V2_COLLECTION", "corpus-full--ko-sroberta-multitask--chunk")
MODEL = os.getenv("RAG_V2_MODEL", "jhgan/ko-sroberta-multitask")

TYPES = {
    "INST": "기관 사칭 (검찰 · 경찰 · 금감원, 셀프감금 유도 포함)",
    "CARD": "카드사 · 결제 사칭 (카드 발급 · 해외결제 문자, 카드 배송원 사칭)",
    "LOAN": "대출 빙자 (저금리 대환대출, 상환금 명목 송금 요구)",
    "FAMILY": "가족 · 지인 사칭 (자녀 납치 빙자, AI 음성 복제, 메신저 사칭)",
    "SMISH": "택배 · 문자 링크 (스미싱, 악성 앱 설치 유도)",
    "INVEST": "투자 리딩방 · 금 직거래 (딥페이크 투자 권유, 금 거래 자금세탁)",
}

server = MCPServer(
    name="voiceguardian",
    instructions="보이스피싱 수법을 실제 보도 기사로 찾아 주는 도구입니다. 답할 때 결과의 url을 출처로 함께 적으세요.",
)


@server.tool(description="보이스피싱 · 금융사기 수법을 실제 뉴스 기사에서 찾는다. 같은 사건의 중복 보도는 하나로 묶어, 서로 다른 사건을 돌려준다.")
def search_phishing_cases(query: str, top_k: int = 3) -> str:
    """query: 수법이나 상황 (예: '카드 배송원 사칭', '딸 목소리로 돈을 요구하는 전화'). top_k: 1~5."""
    from src.rag.search import search

    results = search(query, COLLECTION, MODEL, top_k=max(1, min(int(top_k), 5)))
    return json.dumps([{"title": r["title"], "date": r["date"], "url": r["url"], "excerpt": r["content"][:400]}
                       for r in results], ensure_ascii=False, indent=1)


@server.tool(description="훈련에서 다루는 보이스피싱 수법 유형 6개와 설명을 돌려준다.")
def list_scam_types() -> str:
    return json.dumps(TYPES, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    server.run("stdio")
