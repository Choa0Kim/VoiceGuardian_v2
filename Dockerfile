# VoiceGuardian API (개인 리팩토링, 2026.12)
# LLM은 컨테이너 밖(호스트)의 Ollama를 쓴다. 임베딩은 컨테이너 안에서 CPU로 돈다.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf EMBED_DEVICE=cpu
WORKDIR /app

RUN pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-v2.txt .
RUN pip install -r requirements-v2.txt

COPY src ./src
COPY eval/__init__.py eval/__init__.py
COPY eval/rag ./eval/rag
COPY Data/news ./Data/news

EXPOSE 8000
# 시작할 때 RAG v2 인덱스가 없으면 만든다 (모델은 /models 볼륨에 캐시)
CMD ["sh", "-c", "python -m src.rag.ensure_index && uvicorn src.api.main:api --host 0.0.0.0 --port 8000"]
