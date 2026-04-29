# 📅 Schedule-AI

**LangChain + RAG + Multi-Agent 기반 대화형 일정 관리 웹앱**

-----

## 🎯 프로젝트 개요

자연어로 일정을 추가·조회·삭제·검색·추천할 수 있는 AI 일정 관리 웹앱입니다.
LangChain, RAG, LangGraph 멀티 에이전트 구조를 직접 설계·구현했습니다.

-----

## 🛠 기술 스택

|분류      |기술                                  |
|--------|------------------------------------|
|LLM     |OpenAI GPT-4o-mini                  |
|AI 프레임워크|LangChain, LangGraph                |
|RAG     |FAISS VectorStore, OpenAI Embeddings|
|백엔드     |FastAPI, Uvicorn                    |
|프론트엔드   |HTML, CSS, JavaScript (Fetch API)   |
|저장소     |JSON 파일, FAISS 인덱스                  |
|환경      |Python 3.12, venv                   |

-----

## 🏗 시스템 아키텍처

```
사용자 입력 (브라우저)
        ↓
FastAPI POST /chat
        ↓
LangGraph Supervisor Agent  ← 사용자 의도 분석 · 라우팅
        ↓
┌───────────────────────────────────┐
│  일정 관리 Agent  추가/조회/삭제  │
│  일정 검색 Agent  RAG 유사도 검색 │
│  일정 추천 Agent  빈 시간 분석    │
└───────────────────────────────────┘
        ↓
Tool 실행 → JSON 저장 + FAISS 인덱스 갱신
        ↓
FastAPI JSONResponse → 브라우저 렌더링
```

-----

## ✨ 주요 기능

### 1. 자연어 일정 추가 (날짜 파싱 포함)

```
입력: "다음주 월요일 오전 10시 치과 예약 추가해줘"
저장: "2026/05/04 월요일 오전 10시 치과 예약"
```

- Python이 날짜 직접 계산 → LLM에 정확한 날짜표 주입
- 오전/오후 자동 판별 및 표시

### 2. RAG 기반 일정 검색

```
입력: "병원 관련 일정 있어?"
처리: FAISS 벡터 유사도 검색 → 관련 일정 top-3 추출
```

- OpenAI Embeddings로 일정 텍스트 벡터화
- 의미 기반 검색 (키워드 불일치도 검색 가능)

### 3. 멀티 Agent 라우팅 (LangGraph)

```
Supervisor Agent가 사용자 의도 분석
→ manage  : 일정 관리 Agent 실행
→ search  : 일정 검색 Agent 실행
→ recommend: 일정 추천 Agent 실행
```

### 4. 빈 시간 분석 + 일정 추천

```
입력: "이번 주 운동할 시간 추천해줘"
처리: 저장된 일정 분석 → 빈 시간 파악 → 2~3개 옵션 추천
```

### 5. 하네스 엔지니어링 적용

- 시스템 프롬프트로 Agent 행동 규칙 강제
- LLM이 대화 이력만 참조하는 버그 해결
- Tool docstring 품질로 선택 정확도 향상

-----

## 📁 프로젝트 구조

```
schedule-ai/
├── app_v2.py          # 멀티 Agent FastAPI 메인 (최종)
├── app.py             # 단일 Agent FastAPI (v1)
├── day01_chain.py     # LCEL 기본 체인 실습
├── day02_chain.py     # 대화 메모리 실습
├── day03_chain.py     # Tool Calling Agent 실습
├── day04_rag.py       # RAG + FAISS 실습
├── templates/
│   └── index.html     # 채팅 UI
├── static/
│   └── style.css      # 스타일
├── schedules.json     # 일정 데이터 저장소
├── schedules_faiss/   # FAISS 벡터 인덱스
│   ├── index.faiss
│   └── index.pkl
├── .env               # API 키 (gitignore)
└── requirements.txt   # 패키지 목록
```

-----

## 🚀 실행 방법

### 1. 환경 설정

```bash
git clone https://github.com/yahokim2/[저장소명]
cd schedule-ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. API 키 설정

```bash
# .env 파일 생성
OPENAI_API_KEY=sk-your-api-key-here
```

### 3. 서버 실행

```bash
uvicorn app_v2:app --reload
```

### 4. 브라우저 접속

```
http://localhost:8000
```

-----

## 💬 사용 예시

```
"다음주 화요일 오후 3시 팀 미팅 추가해줘"
"이번 주 일정 전체 알려줘"
"치과 관련 일정 있어?"
"1번 일정 삭제해줘"
"이번 주 운동할 시간 추천해줘"
```

-----

## 📚 학습 단계별 구현 내용

|단계 |파일            |핵심 개념                              |
|---|--------------|-----------------------------------|
|1일차|day01_chain.py|LCEL 파이프( \| ), ChatPromptTemplate  |
|2일차|day02_chain.py|MessagesPlaceholder, 대화 메모리        |
|3일차|day03_chain.py|@tool, create_react_agent, ReAct 패턴|
|4일차|day04_rag.py  |FAISS, OpenAIEmbeddings, RAG 3단계   |
|5일차|app.py        |FastAPI, 하네스 엔지니어링 튜닝              |
|6일차|app_v2.py     |LangGraph StateGraph, 멀티 Agent     |

-----

## 🔍 핵심 설계 포인트

**1. RAG를 프레임워크 없이 먼저 직접 구현**

> LangChain 없이 FAISS + OpenAI API를 직접 연결해서
> 프레임워크가 무엇을 추상화하는지 원리부터 이해

**2. Tool docstring이 Agent 품질을 결정**

> LLM은 docstring만 읽고 Tool을 선택
> 명확한 설명 + 사용 예시 → 선택 정확도 향상

**3. 하네스 엔지니어링 실전 적용**

> LLM이 대화 이력만 참조하고 Tool을 호출하지 않는 버그 발견
> 시스템 프롬프트로 강제 → “LLM이 실수할 수 없는 환경 설계”

**4. 날짜 계산은 Python이, 의도 파악은 LLM이**

> LLM에게 날짜 계산 맡기면 오류 발생
> Python이 정확한 날짜표 계산 후 LLM에 주입

-----

## 📦 requirements.txt 생성 방법

```bash
pip freeze > requirements.txt
```
