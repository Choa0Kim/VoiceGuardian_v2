# STT (Speech-to-Text) — OpenAI Whisper API 래퍼
# 오디오 바이트를 받아 한국어 텍스트로 변환

from __future__ import annotations

import io
import logging

from ..config import OPENAI_API_KEY

logger = logging.getLogger(__name__)


def transcribe_audio(
    audio_bytes: bytes,
    *,
    language: str = "ko",
    filename: str = "recording.wav",
) -> str:
    """
    오디오 바이트를 OpenAI Whisper API로 전사(transcription)합니다.

    Args:
        audio_bytes: WAV/WebM 등의 오디오 바이너리
        language: 인식 언어 (기본 한국어)
        filename: API에 전달할 파일명 (확장자로 포맷 추론)

    Returns:
        전사된 텍스트 문자열. 실패 시 빈 문자열.
    """
    if not audio_bytes:
        logger.warning("STT: 오디오 데이터가 비어있습니다.")
        return ""

    if not OPENAI_API_KEY:
        logger.error("STT: OPENAI_API_KEY가 설정되지 않았습니다.")
        return ""

    try:
        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)

        audio_file = io.BytesIO(audio_bytes)
        audio_file.name = filename

        logger.info("STT: Whisper API 호출 중... (오디오 크기: %.1f KB)", len(audio_bytes) / 1024)

        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language=language,
        )

        text = response.text.strip()
        logger.info("STT: 전사 완료 — '%s'", text[:100])
        return text

    except ImportError:
        logger.error("STT: openai 패키지가 설치되지 않았습니다. `pip install openai`")
        return ""
    except Exception as e:
        logger.error("STT: Whisper API 호출 실패 — %s", e)
        return ""
