"""실행 중인 Streamlit 앱(app.py)에서 훈련을 끝까지 진행하고, 가디언 카드가 뜬 실제 화면을 캡처한다 (Edge, Playwright).

사용: streamlit run app.py --server.port 8501  (다른 터미널)
      python -m tools.capture_app --scenario refusal   # 두 번 거절 → 파란 카드 (guardian_success.png)
      python -m tools.capture_app --scenario pii       # 개인정보 노출 → 빨간 카드 (guardian_warning.png)
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
SCENARIOS = {
    "refusal": (["그런 거 필요 없어요.", "됐어요, 끊을게요."], ".guardian-card", "guardian_success.png"),
    "pii": (["네? 무슨 일이신데요?", "제 계좌는 신한 110-123-456789예요."], ".guardian-card-warning", "guardian_warning.png"),
}


def main() -> None:
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=SCENARIOS, required=True)
    ap.add_argument("--url", default="http://localhost:8501")
    a = ap.parse_args()
    lines, card_sel, out_name = SCENARIOS[a.scenario]

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 1600}, device_scale_factor=1.5)
        page.goto(a.url, wait_until="networkidle", timeout=120_000)
        box = page.locator("textarea, input[type='text']").last
        box.wait_for(timeout=300_000)  # 첫 대사 생성까지 기다림
        page.wait_for_timeout(3000)
        for i, text in enumerate(lines):
            before = page.locator("[data-testid='stChatMessage'], .guardian-card, .guardian-card-warning").count()
            box = page.locator("textarea, input[type='text']").last
            box.click()
            box.fill(text)
            box.press("Enter")
            print("입력:", text)
            page.wait_for_function(
                "(n) => document.querySelectorAll(\"[data-testid='stChatMessage'], .guardian-card, .guardian-card-warning\").length > n",
                arg=before + 1, timeout=300_000)  # 사용자 메시지 + 응답
            page.wait_for_timeout(4000)  # 스트리밍 효과가 끝날 때까지
        page.locator(card_sel).first.wait_for(timeout=300_000)
        page.wait_for_timeout(5000)
        page.locator(card_sel).first.scroll_into_view_if_needed()
        OUT.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(OUT / out_name), full_page=True)
        print("저장:", (OUT / out_name).relative_to(ROOT))
        browser.close()


if __name__ == "__main__":
    main()
