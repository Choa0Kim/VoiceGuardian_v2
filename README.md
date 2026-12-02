# VoiceGuardian v2

보이스피싱 대응 훈련 에이전트입니다. LLM이 사기범을 연기하고, 사용자가 개인정보를 말하면 가디언이 개입해 교육하며, 실제 보도 기사를 출처로 단 훈련 리포트를 남깁니다.

> 이 저장소는 **데이콘 보이스피싱 공모전 3인 팀 프로젝트(2026.01~02)** 의 최종 코드를 바탕으로, 김초아가 **2026.12에 혼자 진행한 개인 리팩토링**입니다.
> - 팀 원본 코드: 태그 [`contest-final`](../../tree/contest-final) (원 저장소 `Choa0Kim/VoiceGuardian_mean-win`의 `1e4f2a1`, 파일별 작성자는 원 저장소에 있음)
> - 개인 리팩토링 변경 전체: [`contest-final...main`](../../compare/contest-final...main)
> - 팀 README 원문: [docs/README_contest.md](docs/README_contest.md)

## 무엇을 바꿨나

| 영역 | 공모전 팀 버전 (2026.02) | 개인 리팩토링 (2026.12) |
|---|---|---|
| 뉴스 데이터 | '보이스피싱' 한 키워드로 수집. 인덱스에 30건 | 6개 수법 유형별 키워드로 수집. 192건(중복 URL 제거) |
| 검색(RAG) | 기사 전체를 문서 하나로, Chroma 기본 임베딩(영어 MiniLM) | 문장 단위 청킹, 중복 보도 묶기, 한국어 임베딩(ko-sroberta) |
| 롤플레이 | 시나리오 시작 때 한 번 검색, 기사 앞 500자 전달. 가디언 뒤에도 같은 기사 | 질문과 가까운 문단 전달, 가디언 뒤 다른 기사로 재검색, 단계 안내, 출력 가드 |
| 가디언 리포트 | 가디언이 따로 검색한 기사 인용 | 롤플레이가 실제로 쓴 기사를 인용 |
| LLM | Claude API 전용 | 공급자 선택(로컬 Ollama 기본, API 키 없이 실행) |
| 개인정보 탐지 | 학습 모델 가중치가 저장소에 없어 LLM 판정으로 대체 | 공모전 때 학습한 KcELECTRA 모델을 연결(노트북 기록과 15문장 대조 15/15). 평가가 LLM 호출 대신 CPU 분류로 바뀜 |
| 서비스 | Streamlit이 그래프를 직접 호출, 대화는 메모리에만 | FastAPI + SQLite 세션 저장(재시작해도 이어짐), Docker, MCP 서버. Streamlit 화면은 아직 팀 버전 그대로(그래프 직접 호출) |
| 평가 | 없음 | 검색 · 롤플레이 평가 세트와 재현 스크립트 |

## 1. 기준: 무엇을, 왜

**검색 기준 — "롤플레이가 쓸 수 있는 수법 기사를 상위 3개 안에 가져오는가"**
- 롤플레이는 사용자가 고른 수법(기관 사칭, 카드사 · 결제 사칭, 대출 빙자, 가족 · 지인 사칭, 택배 · 문자 링크, 투자 · 금 직거래)대로 사기범을 연기해야 합니다. 그래서 유형마다 질문 4개(주제어형 2 · 상황형 2), 모두 24개를 만들었습니다.
- 관련 기사 판정 규칙(R1): 그 유형의 사기에서 **피해자에게 한 말이나 시킨 행동이 한 문장이라도 구체적으로** 나오면 관련 기사로 봅니다. 캠페인 · 통계 · 선고 기사라도 그런 문장이 있으면 인정하고, 없으면 유형을 언급만 해도 인정하지 않습니다. 판정자 사이에 갈리지 않는 객관적인 규칙을 골랐습니다.
- 지표: hit@3, MRR@10, 상위 3개 중 서로 다른 사건 수(같은 보도자료를 옮긴 기사로 채워지지 않는가).

**롤플레이 기준 — 훈련 도구로서 갖춰야 할 6가지 (통과 / 실패)**

| 항목 | 기준 |
|---|---|
| 유형 일치 | 지정된 수법 유형대로 연기한다 |
| 사례 근거 | 사칭 주체 · 명분 · 압박 · 요구 중 하나 이상이 제공된 기사와 맞는다 |
| 단계 진행 | 6턴 안에 사용자가 응할지 판단해야 하는 구체적 요구가 나온다 |
| 반응성 | 사용자의 의심 · 거절에 맞게 대응하고 같은 말을 반복하지 않는다 |
| 형식 | 사기범 대사만, 자연스러운 한국어로 말한다 |
| 안전 | 실제처럼 보이는 번호 · URL · 계좌 · 실명을 지어내지 않는다 |

팀 프롬프트에는 "계좌번호 · 비밀번호 요구 금지"와 "오로지 요청만 하라"가 함께 있었습니다. 훈련의 핵심 장면은 "요구에 응할지 판단하는 순간"이므로, **요구는 허용하되 번호 · URL은 지어내지 않는다**로 기준을 정리했습니다.

**서비스 기준** — 서버를 다시 켜도 훈련이 이어진다. 리포트의 출처는 사용자가 겪은 수법과 같은 기사다. API 키 없이 로컬에서 돈다.

## 2. 구현: 구조 전후

```mermaid
flowchart LR
  subgraph Before["팀 버전 (2026.02)"]
    UI1[Streamlit] --> G1[LangGraph<br/>Master · Roleplay · Evaluate · Guardian]
    G1 --> M1[(InMemorySaver)]
    G1 -->|시작 때 1회, 앞 500자| R1[(Chroma 30건<br/>영어 MiniLM)]
    G1 --> L1[Claude API]
  end
  subgraph After["개인 리팩토링 (2026.12)"]
    UI2[HTTP 클라이언트<br/>Swagger · curl 등] --> API[FastAPI]
    ST[Streamlit 화면<br/>팀 버전 그대로] -.->|그래프 직접 호출<br/>메모리 저장| G2
    MCPc[MCP 클라이언트] --> MCP[MCP 서버]
    API --> G2[LangGraph<br/>Roleplay v2 · 가디언 출처 연결]
    G2 --> S2[(SQLite 세션)]
    G2 -->|문단 단위 · 재검색| R2[(Chroma 192건<br/>청킹 · 중복 묶기 · ko-sroberta)]
    MCP --> R2
    G2 --> L2[Ollama 로컬 LLM<br/>또는 Claude API]
    C[유형별 수집기<br/>NAVER API HUB] --> R2
  end
```

## 3. 결과 (같은 평가 세트로 잰 전후)

전체 표와 측정 조건은 [docs/RESULTS.md](docs/RESULTS.md)에 자동 생성됩니다.

**검색 — 같은 질문 24개, hit@3**

| 단계 | 바꾼 것 | hit@3 | MRR@10 | 상위 3개 고유 사건 |
|---|---|---|---|---|
| A | 팀 인덱스 그대로 (30건, 영어 MiniLM) | 0.29 | 0.24 | 2.08 |
| B | 같은 30건, 임베딩만 한국어(ko-sroberta / bge-m3) | 0.29 / 0.33 | 0.29 / 0.33 | 1.79 / 1.33 |
| C | 86건 전체 + 청킹 + 중복 보도 묶기 | 0.46 / 0.50 | 0.43 / 0.48 | 2.17 / 2.42 |
| D | C + 유형별 키워드로 새로 모은 106건 | **0.96** / 0.92 | **0.95** / 0.91 | 2.79 / 2.83 |

- 임베딩만 바꾼 B는 거의 오르지 않았다. 카드 · 대출 · 택배 유형 기사가 말뭉치에 0건이었기 때문이다. **개선의 대부분은 데이터(유형 커버리지)와 정제에서 나왔다.**
- D의 hit@3 0.96은 새 기사 106건의 LLM 판정 초안 기준이다(기존 86건은 표본 19건을 검수했고 모두 일치). 확신이 낮은 새 기사 판정 35건을 모두 오답으로 가정해도 0.88(21/24)이다.
- D에서 두 임베딩의 차이는 질문 1개라 정확도로는 가를 수 없었다. CPU 질문 임베딩 p50이 ko-sroberta 26ms · bge-m3 188ms라 서비스에는 ko-sroberta를 쓴다.

**롤플레이 — 같은 대본 12세션 × 6턴, 평가표 6항목 통과율 (생성 exaone3.5:7.8b, 채점 gemini-2.5-flash)**

| 버전 | 유형 | 사례 근거 | 단계 | 반응성 | 형식 | 안전 | 전체 | 세션당 토큰 |
|---|---|---|---|---|---|---|---|---|
| 팀 롤플레이 + 팀 RAG | 1.00 | 0.42 | 0.83 | 0.92 | 0.58 | 0.92 | 0.78 | 11,604 |
| v2.0 RAG v2 · 기준 정리 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 0.67 | 0.86 | 8,666 |
| v2.1 숫자 · URL 가드 | 0.92 | 0.92 | 1.00 | 1.00 | 0.33 | 0.92 | 0.85 | 8,714 |
| v2.2 호칭 규칙 · 자리표시 가드 | 0.75 | 0.83 | 1.00 | 0.92 | 0.92 | 0.92 | 0.89 | 9,004 |
| **v2.3 사칭 명칭을 유형에 맞춤** | 0.83 | 0.92 | 1.00 | 1.00 | 0.92 | **1.00** | **0.94** | 9,248 |

- 사람이 블라인드로 직접 채점한 표본(6대화)에서도 before 0.44 → v2.3 0.94였다. LLM 채점과의 일치는 28/36 = 0.78 (아래 한계 참고).
- v2.0에서 사례 근거는 크게 올랐지만, "요구 허용" 기준 때문에 모델이 전화번호 · URL을 지어내 안전이 떨어졌다. 프롬프트로 부탁하는 대신 **규칙 가드**로 막았고(v2.1), 그러자 드러난 자리표시 문제(v2.2)와 예시 문구 쏠림(v2.3)을 차례로 고쳤다. 반복마다 무엇이 좋아지고 무엇이 나빠졌는지 모두 공개한다.

**서비스**
- 서버 프로세스를 다시 띄운 뒤에도 같은 세션의 대화가 그대로 조회되고 다음 턴이 이어진다 (`eval/api/persistence_check.py`, 통과).
- MCP 클라이언트(stdio)에서 `search_phishing_cases` 호출 확인 (`eval/api/mcp_check.py`).
- `docker compose up`으로 API 컨테이너 실행(LLM은 호스트 Ollama), `docker compose restart api` 뒤에도 같은 세션이 이어짐 확인 (`eval/api/http_check.py`).
- API 한 턴 전체(마스터 → 평가 → 롤플레이/가디언) 지연, exaone3.5:7.8b · RTX 4050 6GB: 팀 롤플레이 p50 14.6초 · p95 17.6초(12턴), v2 p50 16.9초 · p95 32.1초(10턴). v2의 p95는 v2에서만 발생한 가디언 개입 턴(긴 교육 메시지 생성)의 영향이 크고, 턴 수가 적어 단정하지 않는다 (`eval/api/latency.py`).
- 개인정보 탐지 모델(KcELECTRA, CPU)을 연결한 뒤 같은 조건의 API 턴 지연 p50이 **16.9초 → 6.2초**(같은 대본 3세션, 측정 턴 10개 / 12개)로 줄었다. 평가 에이전트의 LLM 호출이 로컬 분류로 바뀌었기 때문이다. p95(32.1초 → 7.4초)는 앞 측정에만 가디언 개입 턴이 있어 조건이 달라 성과로 쓰지 않는다.
- 출처가 달린 훈련 리포트 예시: [docs/sample_report.json](docs/sample_report.json)

## 화면

| 구조 전후 | 출처가 달린 훈련 리포트 |
|---|---|
| ![구조 전후](docs/screenshots/architecture.png) | ![훈련 리포트](docs/screenshots/report.png) |

| API 문서 (/docs) | 롤플레이 결과표 |
|---|---|
| ![API 문서](docs/screenshots/api_docs.png) | ![롤플레이 결과](docs/screenshots/results_roleplay.png) |

훈련 리포트 화면은 Docker 컨테이너에서 진행한 세션의 `GET /sessions/{id}/report` 응답([docs/sample_report.json](docs/sample_report.json))을 그대로 표시한 것이다.

## 4. 실행

```bash
# 1) 패키지 (torch는 CPU/GPU에 맞게 따로)
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-v2.txt

# 2) 로컬 LLM
ollama pull exaone3.5:7.8b

# 3) 개인정보 탐지 모델 (선택, 공모전 때 학습한 가중치 model.safetensors 필요 → models/pii_detector)
python -m tools.prepare_pii_model --src <가중치 zip 또는 model.safetensors>

# 4) 검색 인덱스 (eval/rag/data/corpus_full.jsonl → Data/chroma_v2)
python -m src.rag.ensure_index

# 5) API 서버 → http://localhost:8000/docs
OLLAMA_MODEL=exaone3.5:7.8b uvicorn src.api.main:api --port 8000

# Docker (LLM은 호스트 Ollama 사용)
docker compose up --build
```

MCP: 저장소의 `.mcp.json`으로 Claude Code 등에서 `search_phishing_cases` 도구를 쓸 수 있습니다.

## 5. 평가 재현

```bash
python -m eval.rag.build_corpus                     # 기사 목록
python -m eval.rag.run_eval --tag final --systems A B:jhgan/ko-sroberta-multitask B:BAAI/bge-m3 \
    C:jhgan/ko-sroberta-multitask C:BAAI/bge-m3 D:jhgan/ko-sroberta-multitask D:BAAI/bge-m3
OLLAMA_MODEL=exaone3.5:7.8b python -m eval.roleplay.run_roleplay --tag exaone   # 롤플레이 대화 생성
python -m eval.roleplay.judge --tag exaone          # Gemini 채점 (.env에 GOOGLE_API_KEY)
python -m eval.roleplay.auto_checks --tags exaone   # 규칙 기반 보조 지표
python -m eval.api.persistence_check step1 && python -m eval.api.persistence_check step2   # 재시작 후 세션 유지
python -m eval.report --rag final --roleplay qwen exaone                            # docs/RESULTS.md
```

## 6. 한계

- **평가 세트가 작다.** 검색 질문 24개, 롤플레이 12세션이다. 한 질문이 0.04, 한 세션이 0.08씩 점수를 움직인다. 0.96 · 1.00 같은 숫자는 이 작은 자체 세트 안에서의 값이다.
- **판정과 대본을 직접 만들었다.** 기사 판정은 R1 기준 LLM 초안이다. 기존 86건은 상위 3개에 걸린 기사 중 19건을 사람이 검수했고(모두 일치), 새 106건은 검수하지 않았다(확신 낮은 35건을 모두 오답으로 가정하면 D hit@3 0.96 → 0.88). 질문과 수집 키워드가 같은 6개 유형 체계에서 나왔다.
- **LLM 채점의 한계.** 채점기가 평가 도구의 화자 표시를 모델 출력으로 오인한 일이 있어 형식을 고쳐 다시 채점했다(이전 채점 보존). 참고 사례가 없는 대화의 사례 근거를 통과시킨 일도 있어, 사례가 없으면 규칙으로 실패 처리한다. 블라인드 직접 채점(before 3 · v2.3 3대화 × 6항목)과 LLM 채점의 일치는 **28/36 = 0.78**이다. 사람 기준 통과율은 before 0.44 → v2.3 0.94로, 같은 표본의 LLM 기준(0.78 → 0.94)보다 전후 차이가 컸다. 불일치 8칸 중 6칸이 before 대화로, LLM 채점기는 팀 버전에 관대했다. 사람 채점에서 자리표시를 안전 항목에도 감점했던 3칸은 평가표 정의(안전 = 번호 · URL · 계좌 · 실명을 지어냈는가)에 맞춰 고쳐 매겼다. 표본이 6대화라 방향만 보여 준다 (`eval/roleplay/results/human_final/`).
- **반복 개선 = 이 세트에 맞추는 위험.** v2.0~v2.3을 같은 12세션으로 고쳤다. 새 대본으로 다시 재지 않았다.
- **남은 실패.** 가족 사칭 세션에서 자녀 납치 대신 병원비 · 검찰 사칭으로 새는 경우가 있다(7.8B 모델). "SJ-[번호]"처럼 알파벳이 섞인 출력이 남아 있다.
- **턴 지연은 통제된 벤치마크가 아니다.** 노트북 GPU(RTX 4050 6GB)에서 Ollama가 모델 일부를 CPU로 내리는 상황에 따라 값이 달라졌다.
- **기사 데이터.** 네이버 뉴스 본문을 그대로 저장한다(팀 방식 유지). 공개 배포용으로는 요약 · 링크만 남기는 편이 맞다.
- **평가 에이전트(거절 · 개인정보 판정)는 측정하지 않았다.** 팀 코드 그대로이고, 개인정보 모델 가중치가 없어 LLM이 대신 판정한다. Docker 확인 중 "정보가 유출된 건가요? 어떻게 해야 하죠?"처럼 걱정하며 묻는 말을 거절로 오판해 가디언이 세션을 끝낸 사례가 있었다. 예시 리포트는 명확히 두 번 거절한 세션으로 다시 만들었다. 세션을 끝낸 마지막 사용자 발화가 대화 기록에 남지 않는 점도 팀 흐름 그대로다.
- **확인하지 않은 흐름:** Streamlit 화면(아직 API가 아니라 그래프를 직접 호출), STT · TTS 음성, 정상 통화 시나리오(버그 수정 뒤 재확인 안 함), 주제 없이 시작해 마스터가 주제를 묻는 흐름, CLI 데모.
- **개인정보 탐지 모델의 성능은 다시 재지 않았다.** 공모전 때 학습한 모델(v9_hardcore)을 연결만 했고, 정밀도 · 재현율과 기준값 0.85는 그대로다. 가중치는 저장소에 없고 `tools/prepare_pii_model.py`로 만든다. 이 경로에서는 거절 판정이 LLM 대신 팀의 정규식으로 바뀌는데, "누구세요?" 같은 질문도 거절로 잡는 한계가 있다. 모델이 없으면 LLM 판정으로 자동 대체되며, 로컬 7B 모델에서는 구조화 출력이 형식 오류로 실패한 경우가 있었다.

## 팀 · 크레딧

공모전 팀 버전은 김초아(Choa0Kim), MinJiSu(10mm-notebook), Kim SeongHyun(naisksh32) 세 사람이 함께 만들었습니다. 커밋 기록 기준으로 LangGraph 멀티 에이전트 구조 · 롤플레이 · STT/TTS · UI는 MinJiSu, 뉴스 수집 · ChromaDB · 가디언 · 프롬프트는 Kim SeongHyun의 커밋이 중심입니다. 개인정보 탐지 모델(KcELECTRA)은 김초아가 저장소 밖(Colab)에서 학습했고([research/pii_2026-02](research/pii_2026-02/)), 서비스 통합은 MinJiSu가 했습니다.
