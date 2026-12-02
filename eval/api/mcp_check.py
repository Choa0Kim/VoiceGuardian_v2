"""MCP 서버를 실제 MCP 클라이언트(stdio)로 띄워, 도구 목록과 검색 호출이 되는지 확인한다.

사용: python -m eval.api.mcp_check "카드 배송원 사칭"
"""
from __future__ import annotations

import asyncio
import os
import sys

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def main(query: str) -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"],
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("도구:", [t.name for t in tools.tools])
            r = await s.call_tool("search_phishing_cases", {"query": query, "top_k": 3})
            print(r.content[0].text[:1500])


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "카드 배송원 사칭"))
