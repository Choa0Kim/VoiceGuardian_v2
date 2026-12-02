import os

# ============================================================================
# LLM 설정
# ============================================================================
MASTER_MODEL = os.getenv("MASTER_MODEL", "claude-sonnet-4-20250514")
ROLEPLAY_MODEL = os.getenv("ROLEPLAY_MODEL", "claude-sonnet-4-20250514")
EVALUATION_MODEL = os.getenv("EVALUATION_MODEL", "claude-sonnet-4-20250514")
GUARDIAN_MODEL = os.getenv("GUARDIAN_MODEL", "claude-sonnet-4-20250514")
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "claude-sonnet-4-20250514")

MASTER_TEMPERATURE = float(os.getenv("MASTER_TEMPERATURE", "0.3"))
ROLEPLAY_TEMPERATURE = float(os.getenv("ROLEPLAY_TEMPERATURE", "0.8"))
EVALUATION_TEMPERATURE = float(os.getenv("EVALUATION_TEMPERATURE", "0.0"))
GUARDIAN_TEMPERATURE = float(os.getenv("GUARDIAN_TEMPERATURE", "0.5"))
SUMMARY_TEMPERATURE = float(os.getenv("SUMMARY_TEMPERATURE", "0.0"))

MASTER_MAX_TOKENS = int(os.getenv("MASTER_MAX_TOKENS", "512"))
ROLEPLAY_MAX_TOKENS = int(os.getenv("ROLEPLAY_MAX_TOKENS", "512"))
EVALUATION_MAX_TOKENS = int(os.getenv("EVALUATION_MAX_TOKENS", "512"))
GUARDIAN_MAX_TOKENS = int(os.getenv("GUARDIAN_MAX_TOKENS", "1024"))
SUMMARY_MAX_TOKENS = int(os.getenv("SUMMARY_MAX_TOKENS", "512"))

# ============================================================================
# 훈련 세션 설정
# ============================================================================
MAX_TURNS_PHISHING = int(os.getenv("MAX_TURNS_PHISHING", "20"))        # 피싱 시나리오 최대 턴
MAX_TURNS_LEGITIMATE = int(os.getenv("MAX_TURNS_LEGITIMATE", "15"))    # 정상 시나리오 최대 턴
LEGITIMATE_SCENARIO_PROB = float(os.getenv("LEGITIMATE_SCENARIO_PROB", "0.3"))  # 정상 시나리오 확률 (~30%)
SHORT_TERM_MAX_TURNS = int(os.getenv("SHORT_TERM_MAX_TURNS", "10"))    # 단기 메모리 최대 턴 수
SUMMARY_INTERVAL = int(os.getenv("SUMMARY_INTERVAL", "5"))            # 장기 메모리 요약 주기 (턴)

# ============================================================================
# PII 탐지 모델 설정 (KcELECTRA 파인튜닝, CPU 전용)
# ============================================================================
PII_USE_LOCAL_MODEL = os.getenv("PII_USE_LOCAL_MODEL", "true").lower() == "true"  # false → LLM API 사용
# [개인 리팩토링 2026.12] v10(대화체 데이터로 이어 학습, 문장 쌍 입력)이 기본. v9를 쓰려면 PII_MODEL_PATH=models/pii_detector, PII_USE_CONTEXT=false
PII_MODEL_PATH = os.getenv("PII_MODEL_PATH", "models/pii_detector_v10")
PII_USE_CONTEXT = os.getenv("PII_USE_CONTEXT", "true").lower() == "true"  # (직전 사기범 발화, 사용자 발화) 쌍으로 판정
PII_BASE_MODEL = os.getenv("PII_BASE_MODEL", "beomi/KcELECTRA-base-v2022")  # .pt 로드 시 베이스 아키텍처
PII_THRESHOLD = float(os.getenv("PII_THRESHOLD", "0.85"))  # PII 판정 임계값 (0.0~1.0, 높을수록 보수적)

# ============================================================================
# STT / TTS 설정
# ============================================================================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TTS_VOICE = os.getenv("TTS_VOICE", "ko-KR-InJoonNeural")  # 남성: ko-KR-InJoonNeural, 여성: ko-KR-SunHiNeural
TTS_RATE = os.getenv("TTS_RATE", "+0%")  # 말하기 속도 (예: "+10%", "-5%")

# ============================================================================
# RAG / ChromaDB 설정
# ============================================================================
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "Data/chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "MK_NEWS_VECTOR")
CHROMA_TOP_K = int(os.getenv("CHROMA_TOP_K", "3"))
CHROMA_EMBEDDING_MODEL = os.getenv("CHROMA_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ============================================================================
# LangSmith 설정 (선택)
# ============================================================================
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "VoiceGuardian")
LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
