"""포트폴리오용 화면 캡처 (Edge headless).

- report.png       : 실제 API 리포트 응답(JSON)을 카드 형태로 보여 주는 페이지
- architecture.png : README의 구조도(mermaid) 전후
- api_docs.png     : 실행 중인 서버의 Swagger UI (/docs)
- github_readme.png, github_results.png : GitHub 저장소 화면

사용: python -m tools.capture_screenshots --report docs/sample_report.json --api http://localhost:8000
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
SRC = OUT / "src"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
REPO = "https://github.com/Choa0Kim/VoiceGuardian_v2"

BASE_CSS = """
body{font-family:'Malgun Gothic','Apple SD Gothic Neo',sans-serif;background:#f5f6f8;margin:0;padding:32px;color:#1f2328}
.card{background:#fff;border-radius:14px;box-shadow:0 2px 10px rgba(0,0,0,.08);padding:28px 32px;max-width:1100px;margin:0 auto 20px}
h1{font-size:24px;margin:0 0 6px} .sub{color:#6b7280;font-size:14px;margin-bottom:18px}
h2{font-size:17px;margin:22px 0 10px;color:#374151}
.tag{display:inline-block;background:#eef2ff;color:#3730a3;border-radius:999px;padding:3px 12px;font-size:13px;margin-right:6px}
.guardian{background:#f0fdf4;border-left:4px solid #16a34a;padding:16px 20px;border-radius:8px;line-height:1.7;font-size:15px;white-space:pre-wrap}
.src{padding:10px 0;border-bottom:1px solid #eee;font-size:14px} .src a{color:#2563eb;text-decoration:none}
.turn{font-size:14px;line-height:1.6;margin:6px 0} .u{color:#374151} .a{color:#b91c1c}
.foot{color:#9ca3af;font-size:12px;text-align:center;margin-top:10px}
"""


def md_inline(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\[(.+?)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', t)  # 제목 안에 대괄호가 있어도 링크로
    return t


def report_page(report_path: Path) -> Path:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    turns = "".join(
        f'<div class="turn {"u" if m["role"] == "user" else "a"}"><b>{"👤 사용자" if m["role"] == "user" else "🎭 롤플레이"}</b> {html.escape(m["content"][:160])}</div>'
        for m in rep["transcript"] if m["role"] in ("user", "assistant") and m["content"] not in rep["guardian_feedback"])
    guardian = "".join(f'<div class="guardian">{md_inline(g)}</div>' for g in rep["guardian_feedback"]) or "<p>(가디언 개입 없음)</p>"
    sources = "".join(f'<div class="src">📰 <a href="{html.escape(s["url"])}">{html.escape(s["title"])}</a> <span class="sub">{html.escape(s.get("date") or "")}</span></div>'
                      for s in rep["sources"])
    page = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head><body>
<div class="card"><h1>훈련 리포트</h1>
<div class="sub">GET /sessions/{html.escape(rep['session_id'])}/report 응답을 그대로 표시 · VoiceGuardian v2</div>
<span class="tag">수법: {html.escape(rep['topic'])}</span><span class="tag">턴 {rep['turn_count']}</span><span class="tag">거절 {rep['refusal_count']}회</span><span class="tag">{'세션 종료' if rep['ended'] else '진행 중'}</span>
<h2>🛡 가디언 피드백</h2>{guardian}
<h2>📚 롤플레이가 참고한 실제 보도 기사 (출처)</h2>{sources}
<h2>💬 대화 (앞부분)</h2>{turns}</div>
<div class="foot">github.com/Choa0Kim/VoiceGuardian_v2</div></body></html>"""
    p = SRC / "report.html"
    p.write_text(page, encoding="utf-8")
    return p


BEFORE_MMD = """flowchart TB
  UI1[Streamlit] --> G1[LangGraph<br/>Master · Roleplay · Evaluate · Guardian]
  G1 --> M1[(InMemorySaver<br/>재시작하면 대화 사라짐)]
  G1 -->|시나리오 시작 때 1회<br/>기사 앞 500자| R1[(Chroma 30건<br/>기사 통째 · 영어 MiniLM)]
  G1 --> L1[Claude API]
"""
AFTER_MMD = """flowchart TB
  UI2[HTTP 클라이언트<br/>Swagger · curl 등] --> API[FastAPI]
  ST[Streamlit 화면<br/>팀 버전 그대로] -.->|그래프 직접 호출<br/>메모리 저장| G2
  MCPc[MCP 클라이언트] --> MCP[MCP 서버]
  API --> G2[LangGraph<br/>Roleplay v2 · 출력 가드 · 가디언 출처 연결]
  G2 --> S2[(SQLite 세션<br/>재시작해도 이어짐)]
  G2 -->|질문과 가까운 문단<br/>가디언 뒤 재검색| R2[(Chroma 192건<br/>청킹 · 중복 묶기 · ko-sroberta)]
  MCP --> R2
  C[유형별 수집기<br/>NAVER API HUB] --> R2
  G2 --> L2[Ollama 로컬 LLM<br/>또는 Claude API]
"""


def architecture_page() -> Path:
    page = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
.cols{{display:flex;gap:24px}} .col{{flex:1;background:#fff;border-radius:14px;box-shadow:0 2px 10px rgba(0,0,0,.08);padding:20px}}
.col h2{{margin:0 0 12px;text-align:center}} .mermaid{{text-align:center}}</style>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script></head><body>
<h1 style="text-align:center">VoiceGuardian 구조 전후</h1><div class="sub" style="text-align:center">공모전 팀 버전(2026.02) → 개인 리팩토링(2026.12)</div>
<div class="cols"><div class="col"><h2>팀 버전 (2026.02)</h2><pre class="mermaid">{html.escape(BEFORE_MMD)}</pre></div>
<div class="col"><h2>개인 리팩토링 (2026.12)</h2><pre class="mermaid">{html.escape(AFTER_MMD)}</pre></div></div>
<script>mermaid.initialize({{startOnLoad:true, theme:'default'}});</script></body></html>"""
    p = SRC / "architecture.html"
    p.write_text(page, encoding="utf-8")
    return p


def md_table_html(md: str) -> str:
    """docs/RESULTS.md의 제목 · 문단 · 표를 간단한 HTML로 바꾼다."""
    out, table = [], []

    def flush():
        if table:
            rows = [[c.strip() for c in r.strip().strip('|').split('|')] for r in table if not set(r.replace('|', '').strip()) <= set('-: ')]
            head, body = rows[0], rows[1:]
            out.append('<table><tr>' + ''.join(f'<th>{md_inline(c)}</th>' for c in head) + '</tr>' +
                       ''.join('<tr>' + ''.join(f'<td>{md_inline(c)}</td>' for c in r) + '</tr>' for r in body) + '</table>')
            table.clear()
    for line in md.splitlines():
        if line.startswith('|'):
            table.append(line); continue
        flush()
        if line.startswith('# '): out.append(f'<h1>{md_inline(line[2:])}</h1>')
        elif line.startswith('## '): out.append(f'<h2>{md_inline(line[3:])}</h2>')
        elif line.startswith('- '): out.append(f'<div class="li">• {md_inline(line[2:])}</div>')
        elif line.startswith('> '): out.append(f'<div class="sub">{md_inline(line[2:])}</div>')
        elif line.strip(): out.append(f'<p>{md_inline(line)}</p>')
    flush()
    return "\n".join(out)


def results_page(section: str) -> Path:
    md = (ROOT / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    parts = md.split("\n## ")
    pick = {"rag": "1.", "roleplay": "2.", "pii": "4."}[section]
    body = next("## " + p for p in parts if p.startswith(pick))
    css = BASE_CSS + "table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0} th,td{border:1px solid #e5e7eb;padding:6px 8px;text-align:center} th{background:#f3f4f6} td:first-child{text-align:left} .li{font-size:13px;margin:3px 0;color:#4b5563} p{font-size:14px}"
    page = f'<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head><body><div class="card" style="max-width:1500px">{md_table_html(body)}</div></body></html>'
    p = SRC / f"results_{section}.html"
    p.write_text(page, encoding="utf-8")
    return p


def crop(name: str, box: tuple[int, int, int, int]) -> None:
    from PIL import Image

    p = OUT / name
    if p.exists():
        Image.open(p).crop(box).save(p)


def trim(path: Path, pad: int = 24) -> None:
    """아래 · 옆의 빈 배경을 잘라 낸다 (왼쪽 위 픽셀 색을 배경으로 본다)."""
    from PIL import Image, ImageChops

    img = Image.open(path).convert("RGB")
    bg = Image.new("RGB", img.size, img.getpixel((0, 0)))
    box = ImageChops.difference(img, bg).getbbox()
    if box:
        l, t, r, b = box
        img.crop((max(0, l - pad), max(0, t - pad), min(img.width, r + pad), min(img.height, b + pad))).save(path)


def shot(url: str, out: str, w: int = 1400, h: int = 1800, wait_ms: int = 8000, do_trim: bool = True) -> None:
    target = OUT / out
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}",
                    f"--virtual-time-budget={wait_ms}", f"--screenshot={target}", url],
                   check=False, capture_output=True, timeout=120)
    if target.exists() and do_trim:
        trim(target)
    print(("저장" if target.exists() else "실패"), target.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="docs/sample_report.json")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    SRC.mkdir(parents=True, exist_ok=True)
    jobs = {
        "report": lambda: shot(report_page(ROOT / a.report).as_uri(), "report.png", 1200, 1600),
        "architecture": lambda: shot(architecture_page().as_uri(), "architecture.png", 1600, 820, 10000),
        "results_rag": lambda: shot(results_page("rag").as_uri(), "results_rag.png", 1600, 720),
        "results_roleplay": lambda: shot(results_page("roleplay").as_uri(), "results_roleplay.png", 1600, 900),
        "results_pii": lambda: shot(results_page("pii").as_uri(), "results_pii.png", 1500, 1000),
        "api_docs": lambda: shot(f"{a.api}/docs", "api_docs.png", 1400, 1100, 10000, do_trim=False),
        # GitHub 화면은 README 영역만 남긴다 (오른쪽 Contributors는 GitHub 캐시가 늦게 갱신돼 제외)
        "github_readme": lambda: (shot(REPO, "github_readme.png", 1400, 2300, 10000, do_trim=False), crop("github_readme.png", (90, 1075, 1000, 2300))),
    }
    for name, job in jobs.items():
        if not a.only or name in a.only:
            job()


if __name__ == "__main__":
    main()
