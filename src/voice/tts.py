# TTS (Text-to-Speech) — edge-tts 래퍼
# 텍스트를 받아 mp3 오디오 바이트로 변환 (Microsoft Neural TTS, 무료)

from __future__ import annotations

import asyncio
import concurrent.futures
import io
import logging
import re

from ..config import TTS_VOICE, TTS_RATE

logger = logging.getLogger(__name__)

# 모듈 수준 ThreadPoolExecutor (재사용하여 스레드 생성 오버헤드 제거)
_tts_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)


async def _synthesize_async(text: str, voice: str, rate: str) -> bytes:
    """edge-tts 비동기 합성"""
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    buffer = io.BytesIO()

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buffer.write(chunk["data"])

    return buffer.getvalue()


def _truncate_for_tts(text: str, max_chars: int = 400) -> str:
    """TTS용 텍스트를 문장 경계에서 잘라 길이를 제한합니다."""
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars]

    # 한국어 문장 종결 패턴에서 자르기 (마지막 완전한 문장까지)
    match = list(re.finditer(r"[.!?。！？]\s*", truncated))
    if match and match[-1].end() > max_chars // 3:
        return truncated[: match[-1].end()].strip()

    # 문장 종결을 못 찾으면 마지막 쉼표/공백에서 자르기
    last_space = truncated.rfind(" ")
    last_comma = truncated.rfind(",")
    cut = max(last_space, last_comma)
    if cut > max_chars // 3:
        return truncated[:cut].strip()

    return truncated.strip()


def synthesize_speech(
    text: str,
    *,
    voice: str | None = None,
    rate: str | None = None,
    max_chars: int = 400,
) -> bytes:
    """
    텍스트를 mp3 오디오 바이트로 변환합니다.

    Args:
        text: 변환할 텍스트
        voice: TTS 음성 (기본 config.TTS_VOICE)
               - ko-KR-InJoonNeural (남성)
               - ko-KR-SunHiNeural (여성)
        rate: 말하기 속도 (예: "+10%", "-5%", 기본 config.TTS_RATE)
        max_chars: TTS에 전달할 최대 문자 수 (초과 시 문장 경계에서 절단)

    Returns:
        mp3 오디오 바이트. 실패 시 빈 바이트.
    """
    if not text or not text.strip():
        logger.warning("TTS: 텍스트가 비어있습니다.")
        return b""

    voice = voice or TTS_VOICE
    rate = rate or TTS_RATE

    # 긴 텍스트 절단 → 생성 시간 단축
    tts_text = _truncate_for_tts(text.strip(), max_chars)

    logger.info(
        "TTS: 합성 시작 — 음성: %s, 속도: %s, 길이: %d자 (원본 %d자)",
        voice, rate, len(tts_text), len(text),
    )

    try:
        future = _tts_executor.submit(
            lambda: asyncio.run(_synthesize_async(tts_text, voice, rate))
        )
        audio_bytes = future.result(timeout=15)

        logger.info("TTS: 합성 완료 — 오디오 크기: %.1f KB", len(audio_bytes) / 1024)
        return audio_bytes

    except ImportError:
        logger.error("TTS: edge-tts 패키지가 설치되지 않았습니다. `pip install edge-tts`")
        return b""
    except concurrent.futures.TimeoutError:
        logger.error("TTS: 합성 시간 초과 (15초)")
        return b""
    except Exception as e:
        logger.error("TTS: 합성 실패 — %s", e)
        return b""


# 사용 가능한 한국어 음성 목록
KOREAN_VOICES = {
    "남성": "ko-KR-InJoonNeural",
    "여성": "ko-KR-SunHiNeural",
}
