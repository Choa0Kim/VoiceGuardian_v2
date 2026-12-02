from dotenv import load_dotenv
load_dotenv()

import re
import uuid
import time
import base64
import random
import streamlit as st
import streamlit.components.v1 as components
from audio_recorder_streamlit import audio_recorder
from streamlit_extras.bottom_container import bottom
from src.graph.workflow import get_initial_state, run_single_turn
from src.voice.stt import transcribe_audio
from src.voice.tts import synthesize_speech
from src.config import MAX_TURNS_PHISHING

# ============================================================================
# 페이지 설정
# ============================================================================
st.set_page_config(page_title="Voice Guardian", page_icon="🛡️", layout="centered")

# ============================================================================
# 새 대화 리셋 (query param 방식 — 고정 헤더 링크용)
# ============================================================================
if st.query_params.get("reset"):
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.query_params.clear()
    st.rerun()

# ============================================================================
# CSS
# ============================================================================
st.markdown("""
<style>
/* Streamlit 기본 헤더 숨김 (커스텀 헤더 사용) */
header[data-testid="stHeader"] { display: none !important; }

/* 전역 폰트 */
body, p, [class*="st-emotion-cache"] { font-size: 18px; }
.st-chat-message p { font-size: 18px !important; }

/* ── sticky 헤더 지원: 부모 overflow 해제 ── */
section[data-testid="stMain"] > div:first-child,
[data-testid="stMainBlockContainer"],
.stMainBlockContainer {
    overflow: visible !important;
}

/* ── 고정 헤더 (sticky — 콘텐츠 컨테이너 내부에서 자연 정렬) ── */
.sticky-header {
    position: -webkit-sticky;
    position: sticky;
    top: 0; z-index: 100;
    background: white; border-bottom: 2px solid #e8e8e8;
    padding: 14px 0; margin-bottom: 12px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.sticky-header-inner {
    display: flex; align-items: center; justify-content: space-between;
}
.sticky-header-inner h1 {
    margin: 0; font-size: 34px; font-weight: 800; color: #1a1a2e;
    letter-spacing: -0.5px;
}
.reset-btn {
    display: inline-block; padding: 8px 18px; border-radius: 24px;
    background: #f0f2f5; color: #333; text-decoration: none;
    font-size: 14px; font-weight: 600; border: 1px solid #ddd;
    transition: all 0.2s;
}
.reset-btn:hover { background: #e0e3e8; border-color: #bbb; color: #111; }

/* 사이드바 */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 { font-size: 24px !important; }

/* 하단 여백 (입력 바가 콘텐츠를 가리지 않도록) */
section[data-testid="stMain"] .block-container { padding-bottom: 120px; }

/* 하단 입력 바 */
[data-testid="stBottom"] > div {
    padding: 8px 0; border-top: 1px solid #e8e8e8;
    box-shadow: 0 -2px 12px rgba(0,0,0,0.04); backdrop-filter: blur(8px);
}
[data-testid="stBottom"] div[data-testid="stTextInput"] input {
    border-radius: 24px !important; padding: 10px 20px !important;
    border: 1px solid #ddd !important; transition: border-color 0.2s, box-shadow 0.2s;
}
[data-testid="stBottom"] div[data-testid="stTextInput"] input:focus {
    border-color: #4A90D9 !important; box-shadow: 0 0 0 2px rgba(74,144,217,0.15) !important;
}

/* 채팅 버블 간격 */
[data-testid="stChatMessage"] { margin-bottom: 6px; }

/* 숨김 audio */
.hidden-audio { height: 0; overflow: hidden; margin: 0; padding: 0; }

/* ── 가디언 카드 (성공 — 파랑) ── */
.guardian-card {
    background: linear-gradient(135deg, #e8f4fd, #f0f7ff);
    border-left: 4px solid #4A90D9; border-radius: 8px;
    padding: 16px 20px; margin: 8px 0;
}
.guardian-card .guardian-title { font-weight: 800; font-size: 22px; color: #2c5282; margin-bottom: 10px; }
.guardian-card .guardian-body  { font-size: 16px; color: #1a365d; line-height: 1.6; }

/* ── 가디언 카드 (경고 — 빨강) ── */
.guardian-card-warning {
    background: linear-gradient(135deg, #fde8e8, #fff0f0);
    border-left: 4px solid #e53e3e; border-radius: 8px;
    padding: 16px 20px; margin: 8px 0;
}
.guardian-card-warning .guardian-title { font-weight: 800; font-size: 22px; color: #9b2c2c; margin-bottom: 10px; }
.guardian-card-warning .guardian-body  { font-size: 16px; color: #742a2a; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# 고정 헤더 (sticky — 콘텐츠 영역 내부에서 자연 정렬)
# ============================================================================
st.markdown("""
<div class="sticky-header">
  <div class="sticky-header-inner">
    <h1>🛡️ Voice Guardian</h1>
    <a href="?reset=true" class="reset-btn" target="_self">🔄 새 대화</a>
  </div>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# 사이드바
# ============================================================================
st.sidebar.markdown("# 🛡️ Voice Guardian")
page = st.sidebar.radio("페이지", ["💬 훈련", "📋 기록"], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("#### 📊 훈련 상태")
st.sidebar.markdown(f"**진행 턴** &nbsp; `{st.session_state.get('turn_count', 0)}`턴")

st.sidebar.markdown("---")
st.sidebar.markdown("#### 🔊 음성 응답")
voice_mode = st.sidebar.toggle("TTS 재생", value=True, help="AI 응답을 음성으로 읽어줍니다.")
if voice_mode:
    voice_gender = st.sidebar.radio("상대방 음성", ["남성", "여성"], index=0)
    selected_voice = {"남성": "ko-KR-InJoonNeural", "여성": "ko-KR-SunHiNeural"}[voice_gender]
else:
    selected_voice = None

# ============================================================================
# HTML 템플릿
# ============================================================================
_GUARDIAN_SUCCESS_HTML = """
<div class="guardian-card">
  <div class="guardian-title">🛡️ Voice Guardian 피드백</div>
  <div class="guardian-body">{body}</div>
</div>"""

_GUARDIAN_WARNING_HTML = """
<div class="guardian-card-warning">
  <div class="guardian-title">⚠️ Voice Guardian 경고</div>
  <div class="guardian-body">{body}</div>
</div>"""

# ============================================================================
# 헬퍼
# ============================================================================

def _inline_md(text: str) -> str:
    """인라인 마크다운 → HTML (bold, italic, code, link)"""
    # 링크: [text](url) → <a>
    text = re.sub(
        r'\[([^\]]+)\]\((https?://[^\)]+)\)',
        r'<a href="\2" target="_blank" style="color:#2b6cb0;text-decoration:underline">\1</a>',
        text,
    )
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'(?<!\*)\*([^*]+?)\*(?!\*)', r'<em>\1</em>', text)
    text = re.sub(r'`(.+?)`',
                  r'<code style="background:#d8e8f5;padding:1px 4px;border-radius:3px">\1</code>',
                  text)
    return text


def _md_to_html(text: str) -> str:
    """Guardian 피드백용 마크다운 → HTML 변환"""
    lines = text.split('\n')
    result: list[str] = []
    in_ul = in_ol = False

    for line in lines:
        s = line.strip()
        if not s:
            # [2026.12] 빈 줄로 떨어진 번호 목록이 "1. 1. 1."로 따로 시작되던 문제: 빈 줄에서는 목록을 닫지 않는다
            # (목록은 제목 · 문단 · 구분선이 나올 때 닫힌다)
            continue

        # headings
        if s.startswith('### '):
            if in_ul: result.append('</ul>'); in_ul = False
            if in_ol: result.append('</ol>'); in_ol = False
            result.append(f'<h4 style="margin:12px 0 4px;color:inherit">{_inline_md(s[4:])}</h4>')
        elif s.startswith('## '):
            if in_ul: result.append('</ul>'); in_ul = False
            if in_ol: result.append('</ol>'); in_ol = False
            result.append(f'<h3 style="margin:14px 0 4px;color:inherit">{_inline_md(s[3:])}</h3>')
        elif s.startswith('# '):
            if in_ul: result.append('</ul>'); in_ul = False
            if in_ol: result.append('</ol>'); in_ol = False
            result.append(f'<h2 style="margin:16px 0 6px;color:inherit">{_inline_md(s[2:])}</h2>')
        # unordered list
        elif s.startswith(('- ', '* ')):
            if in_ol: result.append('</ol>'); in_ol = False
            if not in_ul: result.append('<ul style="margin:4px 0;padding-left:20px">'); in_ul = True
            result.append(f'<li>{_inline_md(s[2:])}</li>')
        # ordered list
        elif re.match(r'^\d+[.)]\s', s):
            if in_ul: result.append('</ul>'); in_ul = False
            if not in_ol: result.append('<ol style="margin:4px 0;padding-left:20px">'); in_ol = True
            content = re.sub(r'^\d+[.)]\s', '', s)
            result.append(f'<li>{_inline_md(content)}</li>')
        # horizontal rule
        elif s in ('---', '***', '___'):
            if in_ul: result.append('</ul>'); in_ul = False
            if in_ol: result.append('</ol>'); in_ol = False
            result.append('<hr style="margin:10px 0;border-color:#c5d9ed">')
        # paragraph
        else:
            if in_ul: result.append('</ul>'); in_ul = False
            if in_ol: result.append('</ol>'); in_ol = False
            result.append(f'<p style="margin:4px 0">{_inline_md(s)}</p>')

    if in_ul: result.append('</ul>')
    if in_ol: result.append('</ol>')
    return '\n'.join(result)


def _stream_into_placeholder(placeholder, text: str):
    """st.empty() 플레이스홀더에 단어 단위로 점진적 렌더링 (DOM 일관성 보장)."""
    displayed = ""
    for word in text.split(" "):
        displayed += word + " "
        placeholder.markdown(displayed)
        time.sleep(0.08)


def _process_input(user_text: str):
    """사용자 입력 → LangGraph → session_state 업데이트 (렌더링 없음)."""
    st.session_state.messages.append({
        "id": str(uuid.uuid4()),
        "role": "user",
        "content": user_text,
        "is_streamed": True,
    })

    new_state = run_single_turn(
        user_input=user_text, thread_id=st.session_state.thread_id,
    )

    # 메타 동기화
    st.session_state.turn_count = new_state.get("turn_count", 0)

    last_msg = (new_state.get("messages") or [None])[-1]
    if last_msg and last_msg.type == "ai":
        response = last_msg.content
        phase = new_state.get("current_phase", "")
        is_guardian = phase in ("end", "guardian")

        # 가디언 유형 판별: 경고(빨강) vs 성공(파랑)
        guardian_type = "success"
        if is_guardian:
            eval_result = new_state.get("evaluation_result") or {}
            refusal_count = new_state.get("refusal_count", 0)
            turn_count = new_state.get("turn_count", 0)
            is_warning = (
                eval_result.get("is_danger", False)
                or (turn_count >= MAX_TURNS_PHISHING and refusal_count < 2)
            )
            guardian_type = "warning" if is_warning else "success"

        st.session_state.messages.append({
            "id": str(uuid.uuid4()),
            "role": "guardian" if is_guardian else "assistant",
            "content": response,
            "is_streamed": False,
            "guardian_type": guardian_type,
        })

        if phase == "end":
            st.session_state.session_ended = True

        # TTS — 가디언 메시지는 절대 변환하지 않음
        if not is_guardian and voice_mode and selected_voice:
            tts_bytes = synthesize_speech(response, voice=selected_voice, max_chars=400)
            if tts_bytes:
                st.session_state._pending_tts_b64 = base64.b64encode(tts_bytes).decode()


def _handle_text_submit():
    text = st.session_state.get("chat_text_input", "").strip()
    if text:
        st.session_state.pending_text = text
        st.session_state.chat_text_input = ""


# ============================================================================
# 세션 초기화
# ============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ============================================================================
# 💬 훈련 페이지
# ============================================================================
if page == "💬 훈련":

    # ── 최초 진입: 워크플로우 시작 ──
    # thread_id는 초기화 완료 후에만 설정 → 중간에 위젯 클릭으로 리런되어도 안전하게 재시도
    if "thread_id" not in st.session_state:
        session_id = str(uuid.uuid4())

        available_topics = [
            "보이스피싱 최신 수법", "보이스피싱 피해", "보이스피싱",
            "전화 사기", "피싱", "스캠", "전화 금융사기",
            "사칭 보이스피싱", "검찰 사칭", "개인정보 유출",
            "카드사 사칭", "은행원 사칭",
            "원격 제어 앱 설치 유도", "로맨스 스캠", "주식/코인 리딩방 유도"
        ]
        scenario_topic = random.choice(available_topics)

        with st.status("훈련 환경을 준비하고 있습니다…", expanded=True) as status:
            st.write("시나리오를 구성 중입니다.")
            initial_state = get_initial_state(scenario_topic=scenario_topic)
            first_state = run_single_turn(state=initial_state, thread_id=session_id)
            status.update(label="준비 완료!", state="complete", expanded=False)

        # 마지막 AI 메시지만 사용 (안내 메시지 제외 → 시나리오 시작 대사만)
        all_msgs = first_state.get("messages", [])
        last_ai = None
        for m in reversed(all_msgs):
            if m.type == "ai":
                last_ai = m
                break

        st.session_state.messages = []
        if last_ai:
            st.session_state.messages.append({
                "id": str(uuid.uuid4()),
                "role": "assistant",
                "content": last_ai.content,
                "is_streamed": False,   # 첫 출력도 스트리밍 효과 적용
            })
            # 첫 AI 메시지 TTS 생성
            if voice_mode and selected_voice:
                tts_bytes = synthesize_speech(
                    last_ai.content, voice=selected_voice, max_chars=400,
                )
                if tts_bytes:
                    st.session_state._pending_tts_b64 = base64.b64encode(tts_bytes).decode()

        # 초기화 완료 후에만 thread_id 설정 (중간 중단 시 재시도 보장)
        st.session_state.thread_id = session_id
        st.rerun()

    # ── 플래그 수집 ──
    pending_text = st.session_state.pop("pending_text", None)
    pending_audio = st.session_state.pop("pending_audio_bytes", None)
    pending_tts = st.session_state.pop("_pending_tts_b64", None)  # 1회 소비

    # ── 채팅 기록 (유일한 렌더링 지점) ──
    _tts_to_play = None  # 오디오는 루프 밖에서 1회만 재생

    for msg in st.session_state.messages:
        role, content = msg["role"], msg["content"]
        needs_stream = not msg.get("is_streamed", True) and role == "assistant"

        # 1. 가디언 카드
        if role == "guardian":
            needs_guardian_scroll = not msg.get("is_streamed", True)
            msg["is_streamed"] = True
            g_type = msg.get("guardian_type", "success")
            # 스크롤 앵커 (카드 상단으로 이동하기 위한 마커)
            st.markdown('<div id="guardian-anchor"></div>', unsafe_allow_html=True)
            if g_type == "warning":
                st.markdown(
                    _GUARDIAN_WARNING_HTML.format(body=_md_to_html(content)),
                    unsafe_allow_html=True,
                )
                # 경고 알림음 — "경고! 위험한 답변입니다." TTS 생성
                if needs_guardian_scroll and voice_mode and selected_voice:
                    warn_tts = synthesize_speech(
                        "경고! 위험한 답변입니다.", voice=selected_voice, max_chars=100,
                    )
                    if warn_tts:
                        _tts_to_play = base64.b64encode(warn_tts).decode()
            else:
                st.markdown(
                    _GUARDIAN_SUCCESS_HTML.format(body=_md_to_html(content)),
                    unsafe_allow_html=True,
                )
                # 성공 알림음 — "아주 잘 하셨습니다." TTS 생성
                if needs_guardian_scroll and voice_mode and selected_voice:
                    success_tts = synthesize_speech(
                        "아주 잘 하셨습니다.", voice=selected_voice, max_chars=100,
                    )
                    if success_tts:
                        _tts_to_play = base64.b64encode(success_tts).decode()
            # 새로 표시된 가디언 카드 → 스크롤을 카드 상단으로 이동
            if needs_guardian_scroll:
                components.html("""<script>
                    const el = window.parent.document.getElementById('guardian-anchor');
                    if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});
                </script>""", height=0)
            continue

        # 2. 채팅 메시지 — st.empty() 기반으로 DOM 구조 일관성 유지
        with st.chat_message(role):
            placeholder = st.empty()
            if needs_stream:
                # TTS가 있으면 스트리밍 시작 직전에 재생 예약
                if pending_tts:
                    _tts_to_play = pending_tts
                    pending_tts = None  # 중복 방지
                msg["is_streamed"] = True
                _stream_into_placeholder(placeholder, content)
            else:
                placeholder.markdown(content)

    # ── TTS 오디오 재생 (메시지 루프 밖 — DOM 영향 없음) ──
    if _tts_to_play:
        st.markdown(
            f'<div class="hidden-audio"><audio autoplay src="data:audio/mp3;base64,{_tts_to_play}"></audio></div>',
            unsafe_allow_html=True,
        )

    # ── 세션 종료 안내 ──
    if st.session_state.get("session_ended"):
        st.info("✅ 연습이 종료되었습니다. '새 대화' 버튼을 눌러 새로운 훈련을 시작하세요.")

    # ── Pending 입력 처리 ──
    elif pending_text:
        _process_input(pending_text)
        st.rerun()

    elif pending_audio:
        transcribed = transcribe_audio(pending_audio)
        if transcribed:
            _process_input(transcribed)
            st.rerun()
        else:
            st.warning("음성을 인식하지 못했습니다. 다시 시도해주세요.")

    # ── 하단 입력 바 (세션 종료 시 숨김) ──
    if not st.session_state.get("session_ended"):
        with bottom():
            col_text, col_mic = st.columns([9, 1], vertical_alignment="center")
            with col_text:
                st.text_input(
                    "메시지 입력", key="chat_text_input",
                    placeholder="메시지를 입력하세요...",
                    label_visibility="collapsed", on_change=_handle_text_submit,
                )
            with col_mic:
                recorded_audio = audio_recorder(
                    text="", recording_color="#e74c3c", neutral_color="#6c757d",
                    icon_name="microphone", icon_size="2x",
                    pause_threshold=2.5, sample_rate=16_000,
                )

        # ── 새 음성 감지 ──
        if recorded_audio:
            h = hash(recorded_audio)
            if h != st.session_state.get("_last_audio_hash"):
                st.session_state._last_audio_hash = h
                st.session_state.pending_audio_bytes = recorded_audio
                st.rerun()

# ============================================================================
# 📋 기록 페이지
# ============================================================================
elif page == "📋 기록":
    st.markdown("### 📋 대화 기록")
    if not st.session_state.get("messages"):
        st.info("아직 대화 기록이 없습니다. 훈련을 시작해보세요.")
    else:
        for msg in st.session_state.messages:
            role, content = msg["role"], msg["content"]
            if role == "guardian":
                g_type = msg.get("guardian_type", "success")
                tpl = _GUARDIAN_WARNING_HTML if g_type == "warning" else _GUARDIAN_SUCCESS_HTML
                st.markdown(tpl.format(body=_md_to_html(content)), unsafe_allow_html=True)
            elif role == "user":
                st.markdown(f"**🙋 나:** {content}")
            else:
                st.markdown(f"**📞 상대방:** {content}")
