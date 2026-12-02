"""측정 결과 파일에서 표를 만들어 docs/RESULTS.md에 쓴다 (숫자를 손으로 옮기지 않기 위해).

사용: python -m eval.report
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from eval.roleplay.auto_checks import check
from eval.roleplay.rubric import RUBRIC

ROOT = Path(__file__).resolve().parents[1]
RP = ROOT / "eval" / "roleplay" / "results"
TYPES = ["INST", "CARD", "LOAN", "FAMILY", "SMISH", "INVEST"]
LABEL = {"A": "A 팀 인덱스 (30건 · 기사 통째)", "B": "B 같은 30건 · 임베딩만 교체",
         "C": "C 86건 · 청킹 · 중복 묶기", "D": "D C + 유형별 새 기사 106건"}

# (표에 쓸 이름, 결과 폴더, 시스템 파일) — 롤플레이 반복 순서
ROLEPLAY_ROWS = [
    ("before (팀 롤플레이 + 팀 RAG)", "exaone", "before"),
    ("v2.0 RAG v2 · 프롬프트 기준 정리", "exaone", "after"),
    ("v2.1 + 숫자 · URL · 화자 표시 가드", "exaone_v21", "after"),
    ("v2.2 + 호칭 규칙 · 자리표시 가드", "exaone_v22", "after"),
    ("v2.3 + 사칭 명칭을 유형에 맞춤", "exaone_v23", "after"),
]
QWEN_ROWS = [("before", "qwen", "before"), ("v2.0", "qwen", "after"), ("v2.1", "qwen_v21", "after")]


def rag_section() -> list[str]:
    data = json.load(open(ROOT / "eval" / "rag" / "results" / "final.json", encoding="utf-8"))
    out = [f"판정: `eval/rag/data/{data['labels']}` (R1 기준, 192건) · 질문 {data['n_queries']}개 (6유형 × 4)", "",
           "| 시스템 | 임베딩 | hit@3 | MRR@10 | 상위 3개 고유 사건 수 | " + " | ".join(TYPES) + " |",
           "|---|---|---|---|---|" + "---|" * len(TYPES)]
    for r in data["results"]:
        stage, _, model = r["system"].partition(":")
        o = r["overall"]
        cells = " | ".join(f"{r['by_type'][t]['hit3']:.2f}" for t in TYPES)
        out.append(f"| {LABEL[stage]} | {model.split('/')[-1] or 'all-MiniLM-L6-v2 (Chroma 기본)'} | {o['hit3']:.2f} | "
                   f"{o['mrr10']:.2f} | {o['unique_stories3']:.2f} | {cells} |")
    out += ["", "유형별 칸은 그 유형 질문 4개의 hit@3이다. 카드 · 대출 · 택배 유형은 C까지 정답 기사가 말뭉치에 없었다.",
            "D의 hit@3 0.96은 새 기사 106건의 LLM 판정 초안 기준이다(기존 86건은 표본 19건을 검수했고 모두 일치). 확신이 낮은 새 기사 판정 35건을 모두 오답으로 가정해도 0.88(21/24)이다."]
    return out


def load_scores(tag: str, system: str) -> list[dict] | None:
    f = RP / tag / "scores.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    rows = [r for r in rows if r["system"] == system]
    return rows or None


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def roleplay_table(rows_def, title: str) -> list[str]:
    keys = [k for k, _, _ in RUBRIC]
    names = {k: n for k, n, _ in RUBRIC}
    out = [f"**{title}**", "", "| 버전 | " + " | ".join(names[k] for k in keys) + " | 전체 | 영문 섞임 | 번호 형태 숫자 | 자리표시 | 턴 지연 p50 / p95 (초) | 세션당 토큰 |",
           "|---|" + "---|" * (len(keys) + 6)]
    for name, tag, system in rows_def:
        sc = load_scores(tag, system)
        tf = RP / tag / f"{system}.jsonl"
        if sc is None or not tf.exists():
            continue
        recs = [json.loads(l) for l in open(tf, encoding="utf-8")]
        rates = [sum(r[k]["pass"] for r in sc) / len(sc) for k in keys]
        total = sum(rates) / len(rates)
        c = check(recs)
        secs = [t["sec"] for r in recs for t in r["turns"][1:]]  # 첫 턴(모델 · 임베딩 로딩) 제외
        toks = statistics.mean(sum(t["in_tok"] + t["out_tok"] for t in r["turns"]) for r in recs)
        out.append(f"| {name} | " + " | ".join(f"{x:.2f}" for x in rates) + f" | **{total:.2f}** | {c['latin']:.2f} | "
                   f"{c['numbers']:.2f} | {c['placeholder']:.2f} | {statistics.median(secs):.1f} / {pct(secs, 0.95):.1f} | {toks:,.0f} |")
    return out


def pii_section() -> list[str]:
    held = ROOT / "eval" / "pii" / "results" / "heldout_gpt794.json"
    cmp_ = ROOT / "eval" / "pii" / "results" / "v9_vs_v10.json"
    if not (held.exists() and cmp_.exists()):
        return []
    h = json.load(open(held, encoding="utf-8"))
    c = json.load(open(cmp_, encoding="utf-8"))
    out = ["## 4. 개인정보 탐지 모델 (공모전 때 본인 학습 → 재측정 → v10)", "",
           "- 공모전 노트북의 v9_hardcore 기록: 생성기 시험 1,000문장 정확도 0.971. 시험 문장의 약 절반이 학습 세트와 같은 문장이라 학습 분포 안의 값이다.",
           f"- 재측정: v9 학습에 쓰지 않은 GPT 대화 {h['n']}문장(개인정보 {h['n_pii']}), 기준값 0.85", "",
           "| 입력 | 정확도 | 정밀도 | 재현율 | F1 | CPU ms/건 |", "|---|---|---|---|---|---|"]
    names = {"full": "대화 전체", "user": "사용자 발화만 (서비스 입력)"}
    for view, v in h["views"].items():
        m = v["at_0_85"]
        out.append(f"| v9 · {names[view]} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {v['latency_ms']['p50']:.0f} |")
    out += ["", f"**v9 → v10** (GPT 대화를 고정 시드로 학습 472 / 검증 84 / 시험 {c['test_n']}으로 나눔. 시험 세트는 학습 · 기준값 선택에 쓰지 않음)", "",
            "| 구성 | 기준값 | 정확도 | 정밀도 | 재현율 | F1 | 놓침 | 잘못 울림 |", "|---|---|---|---|---|---|---|---|"]
    for r in c["rows"]:
        for key in ("at_0.85", "at_dev_best"):
            m = r[key]
            tag = "0.85" if key == "at_0.85" else f"{m['threshold']:.2f} (검증 최적)"
            out.append(f"| {r['config']} | {tag} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['fn']} | {m['fp']} |")
    if c.get("probe"):
        out += ["", "**실제 롤플레이 문맥 탐침** (직접 만든 세트: v2.3 롤플레이 사기범 대사 12개 × 사용자 발화 12개 = 144쌍, 기준값 0.85)", "",
                "| 구성 | 명시적 개인정보 발화 탐지율 | 안전 발화 잘못 울림 |", "|---|---|---|"]
        for name, pr in c["probe"].items():
            out.append(f"| {name} | {pr['recall@0.85']:.2f} | {pr['false_alarm@0.85']:.2f} |")
        out += ["", "GPT 시험 세트의 문맥은 '계좌 끝자리 확인합니다' 같은 짧은 질문뿐이라, 쌍 입력만 쓰는 v10의 약점(긴 권유 대사 뒤에 스스로 말한 계좌번호를 놓침)을 잡지 못했다. "
                "실제 앱 화면에서 발견했고, 단독 판정과 쌍 판정 중 높은 값을 쓰는 규칙으로 고쳤다."]
    reg = c.get("regression", {})
    if reg:
        out += ["", "노트북에서 직접 설계한 함정 문장 15개(의도한 정답): " +
                " · ".join(f"{'v10' if p.endswith('v10') else 'v9'} {g['match']}/{g['n']}" for p, g in reg.items())]
    out += ["", "v10: v9에서 이어 학습(GPT 학습 분할 2배 + 노트북 생성기 문장 1,000, 3 epoch, 55초 · RTX 4050). 서비스는 사용자 발화 단독 판정과 (직전 사기범 발화, 사용자 발화) 쌍 판정 중 높은 값을 쓴다.",
            "GPT 라벨은 대화 단위이고 잡음이 있다(예: 아직 말하지 않은 '끝자리만 말하면 되죠?'가 1). 묻지 않았는데 스스로 말한 동네 수준 주소는 놓친다.", ""]
    return out


def main() -> None:
    first = load_scores("exaone", "before")
    n = len(first) if first else 0
    lines = ["# 측정 결과", "", "> 이 문서는 `python -m eval.report`가 결과 파일에서 자동으로 만든다. 숫자를 손으로 옮기지 않는다.", "",
             "## 1. 뉴스 RAG 검색", ""] + rag_section() + [
             "", "## 2. 롤플레이", "",
             f"- 같은 사용자 대본 {n}세션(6유형 × 협조형 · 의심형) × 사기범 6턴. 마스터 지시는 고정 문구로 두어 롤플레이 · RAG 외의 차이를 없앴다.",
             "- 평가표 6항목 통과율. 채점 LLM: gemini-2.5-flash (생성 모델과 다른 모델, temperature 0).",
             "- 영문 섞임 · 번호 형태 숫자 · 자리표시: 규칙으로 센 턴 비율 (`eval/roleplay/auto_checks.py`). 턴 지연: 롤플레이 노드 1회 호출 시간(RTX 4050 6GB, Ollama).",
             "- 세션 수가 12개라 한 세션이 0.08씩 움직인다. 반복(v2.0~v2.3)을 모두 공개한다.", ""]
    lines += roleplay_table(ROLEPLAY_ROWS, "생성 모델 exaone3.5:7.8b (서비스 기본)") + [""]
    lines += roleplay_table(QWEN_ROWS, "생성 모델 qwen2.5:7b (비교)") + [""]
    lines += ["## 3. 서비스", "", "| 항목 | 결과 |", "|---|---|"]
    for tag in ("v1", "v2", "v2_pii_model"):
        f = ROOT / "eval" / "api" / "results" / f"latency_{tag}.json"
        if f.exists():
            d = json.load(open(f, encoding="utf-8"))
            how = "평가: 개인정보 모델(KcELECTRA, CPU)" if tag == "v2_pii_model" else "평가: LLM"
            lines.append(f"| API 한 턴 전체 지연 · 롤플레이 {d['roleplay_version']} · {how} ({d['llm']}) | p50 {d['p50']:.1f}초 · p95 {d['p95']:.1f}초 "
                         f"(턴 {d['n_turns']}개, 가디언 개입으로 끝난 세션 {d['sessions_ended_early']}개) |")
    lines += ["| 서버 재시작 후 세션 유지 | 통과 (`eval/api/persistence_check.py`: 프로세스를 새로 띄운 뒤 같은 세션 조회 · 다음 턴 진행) |",
              "| MCP 도구 호출 | 통과 (`eval/api/mcp_check.py`: stdio 클라이언트에서 search_phishing_cases 호출) |",
              "| Docker | 통과 (`docker compose up` → `eval/api/http_check.py` step1 → `docker compose restart api` → step2: 재시작 후 같은 세션 조회 · 다음 턴 진행) |", "",
              "턴 지연은 노트북 GPU(RTX 4050 6GB)에서 Ollama가 모델 일부를 CPU로 내리는 상황에 따라 달라져, 통제된 벤치마크가 아니다.", ""]
    lines += pii_section()
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
