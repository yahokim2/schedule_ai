# ============================================================
# app.py — FastAPI 웹앱 (Day 05)
# ============================================================
# 핵심 개념 1: FastAPI
#   Python 기반 고성능 웹 프레임워크
#   @app.get(), @app.post() 데코레이터로 API 엔드포인트 정의
#   uvicorn으로 실행하는 ASGI 서버
#
# 핵심 개념 2: Jinja2 템플릿
#   HTML 파일을 동적으로 렌더링하는 템플릿 엔진
#   templates/index.html을 브라우저에 전달
#
# 핵심 개념 3: REST API 구조
#   GET  /          → 웹 페이지(HTML) 반환
#   POST /chat      → 사용자 메시지 받아서 AI 응답 반환
#   GET  /schedules → 저장된 일정 목록 반환 (사이드바용)
#
# 핵심 개념 4: 하네스 엔지니어링 적용
#   시스템 프롬프트로 Agent 행동 규칙 강제
#   "반드시 Tool을 호출하라" → LLM이 대화 이력만 참조하는 문제 해결
#   LLM이 실수할 수 없는 환경을 설계하는 것이 핵심
# ============================================================

from dotenv import load_dotenv
import os
import json
from datetime import datetime

# FastAPI: 웹 프레임워크
# Request: HTTP 요청 객체 (클라이언트에서 온 데이터 접근)
# HTMLResponse: HTML 문자열을 HTTP 응답으로 반환
# JSONResponse: 딕셔너리를 JSON 형태로 HTTP 응답으로 반환
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

# StaticFiles: CSS, JS, 이미지 등 정적 파일 서빙
# Jinja2Templates: HTML 템플릿 렌더링 엔진
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool

# SystemMessage: 시스템 프롬프트를 메시지 객체로 감싸는 클래스
# Agent의 행동 규칙을 강제할 때 사용
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from langgraph.prebuilt import create_react_agent

load_dotenv()

# ── FastAPI 앱 초기화 ─────────────────────────────────────
# FastAPI(): 웹 앱 인스턴스 생성
app = FastAPI()

# StaticFiles: /static URL로 접근 시 static/ 폴더 파일 제공
# 브라우저가 /static/style.css 요청 → static/style.css 파일 반환
app.mount("/static", StaticFiles(directory="static"), name="static")

# Jinja2Templates: templates/ 폴더에서 HTML 파일 찾아서 렌더링
templates = Jinja2Templates(directory="templates")

# ── 파일 경로 ─────────────────────────────────────────────
SCHEDULE_FILE = "schedules.json"
FAISS_INDEX   = "schedules_faiss"

# ── 대화 이력 (서버 메모리) ───────────────────────────────
# 서버가 실행되는 동안 대화 이력을 메모리에 유지
# 단점: 서버 재시작 시 초기화됨
# 개선 방향: Redis, DB 등 외부 저장소로 이관 (6일차 이후)
history = []

# ── JSON 저장/불러오기 ────────────────────────────────────
def load_schedules() -> list:
    if os.path.exists(SCHEDULE_FILE):
        with open(SCHEDULE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_schedules(schedules: list):
    with open(SCHEDULE_FILE, "w", encoding="utf-8") as f:
        json.dump(schedules, f, ensure_ascii=False, indent=2)

# ── 임베딩 모델 초기화 ────────────────────────────────────
# 서버 시작 시 한 번만 초기화
# 매 요청마다 새로 만들면 비효율적
embeddings = OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# ── FAISS 관리 함수 ───────────────────────────────────────
def rebuild_faiss():
    """JSON 파일 기준으로 FAISS 인덱스 재구성
    일정 추가/삭제 시마다 호출해서 동기화 유지"""
    schedules = load_schedules()
    if schedules:
        texts = [s["content"] for s in schedules]
        vs = FAISS.from_texts(texts, embeddings)
        vs.save_local(FAISS_INDEX)

def search_faiss(query: str, k: int = 3) -> list:
    """RAG Retrieval 단계: 질문과 유사한 일정 top-k 반환"""
    if not os.path.exists(FAISS_INDEX):
        return []
    vs = FAISS.load_local(
        FAISS_INDEX, embeddings,
        allow_dangerous_deserialization=True
    )
    results = vs.similarity_search(query, k=k)
    return [r.page_content for r in results]

# ── Tool 정의 ─────────────────────────────────────────────
# Day 04와 동일한 Tool 구성
# @tool 데코레이터 → LangChain Tool 객체로 변환
# docstring → LLM이 읽는 Tool 선택 기준

@tool
def add_schedule(content: str) -> str:
    """사용자의 일정을 추가합니다.
    사용 예: '내일 오후 2시 미팅 추가해줘'"""
    schedules = load_schedules()
    schedules.append({
        "content": content,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    })
    save_schedules(schedules)
    rebuild_faiss()
    return f"✅ '{content}' 일정을 저장했습니다."

@tool
def get_schedules() -> str:
    """저장된 전체 일정 목록을 보여줍니다.
    사용 예: '전체 일정 알려줘', '일정 목록 보여줘'
    전체 조회가 필요할 때 사용합니다."""
    schedules = load_schedules()
    if not schedules:
        return "저장된 일정이 없습니다."
    result = "📅 전체 일정:\n"
    for i, s in enumerate(schedules, 1):
        result += f"{i}. {s['content']} ({s['created_at']})\n"
    return result

@tool
def delete_schedule(index: int) -> str:
    """번호 하나의 일정만 삭제합니다. 반드시 하나씩만 삭제합니다.
    여러 개 삭제 요청 시 번호마다 각각 따로 호출하세요.
    사용 예: '3번 삭제' → index=3 한 번만 호출"""
    schedules = load_schedules()
    if not schedules:
        return "삭제할 일정이 없습니다."
    if index < 1 or index > len(schedules):
        return f"1~{len(schedules)} 사이의 번호를 입력해주세요."
    deleted = schedules.pop(index - 1)
    save_schedules(schedules)
    rebuild_faiss()
    return f"🗑️ '{deleted['content']}' 삭제했습니다."

@tool
def search_schedule(query: str) -> str:
    """특정 키워드나 주제로 관련 일정을 벡터 검색합니다.
    사용 예: '병원 관련 일정 있어?', '이번 주 회의 일정 찾아줘'
    전체 조회가 아닌 특정 내용을 찾을 때 사용합니다."""
    results = search_faiss(query, k=3)
    if not results:
        return "관련 일정을 찾을 수 없습니다."
    result = f"🔍 '{query}' 관련 일정:\n"
    for i, r in enumerate(results, 1):
        result += f"{i}. {r}\n"
    return result

# ── LLM 설정 ─────────────────────────────────────────────
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# ── Tools 리스트 ──────────────────────────────────────────
tools = [add_schedule, get_schedules, delete_schedule, search_schedule]

# ── 시스템 프롬프트 (하네스 엔지니어링) ──────────────────
# Day 05 튜닝에서 발견한 문제:
# LLM이 대화 이력만 참조하고 Tool을 호출하지 않는 경우 발생
# → 채팅 응답과 사이드바 데이터가 불일치하는 버그
#
# 해결: 시스템 프롬프트로 Tool 호출을 강제
# "LLM이 실수할 수 없는 환경을 설계" = 하네스 엔지니어링
system_message = """당신은 일정 관리 비서입니다.
반드시 다음 규칙을 따르세요:
1. 일정 조회 시 반드시 get_schedules Tool을 호출하세요.
   대화 이력으로 답하지 마세요.
2. 일정 삭제 시 반드시 delete_schedule Tool을 호출하세요.
3. 일정 검색 시 반드시 search_schedule Tool을 호출하세요.
4. 절대로 Tool 호출 없이 일정 관련 답변을 하지 마세요."""

# ── Agent 생성 ────────────────────────────────────────────
# create_react_agent: ReAct 패턴 Agent
# llm: 추론 담당
# tools: 실행 가능한 Tool 목록
# prompt: 시스템 프롬프트 (행동 규칙 강제)
agent = create_react_agent(llm, tools, prompt=system_message)

# 서버 시작 시 FAISS 인덱스 재구성
# JSON 파일과 벡터 DB 동기화
rebuild_faiss()

# ============================================================
# API 엔드포인트 정의
# ============================================================

# ── GET / ─────────────────────────────────────────────────
# 브라우저가 localhost:8000 접속 시 호출
# index.html을 렌더링해서 반환
# response_class=HTMLResponse: 반환 타입이 HTML임을 명시
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    # TemplateResponse: templates/index.html 렌더링
    # request: Jinja2가 요청 정보 접근에 필요한 객체
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )

# ── POST /chat ────────────────────────────────────────────
# 브라우저 JavaScript가 fetch('/chat', {method: 'POST'}) 로 호출
# 사용자 메시지를 받아서 AI 응답을 JSON으로 반환
#
# 요청 형식 (JSON):
# { "message": "내일 오후 2시 미팅 추가해줘" }
#
# 응답 형식 (JSON):
# { "reply": "✅ 미팅 일정을 저장했습니다." }
@app.post("/chat")
async def chat(request: Request):
    # request.json(): HTTP 요청 body를 딕셔너리로 파싱
    data = await request.json()
    user_input = data.get("message", "").strip()

    # 빈 입력 처리
    if not user_input:
        return JSONResponse({"reply": "메시지를 입력해주세요."})

    # ── Agent 실행 ────────────────────────────────────────
    # history: 서버 메모리에 누적된 대화 이력
    # *history: 리스트 언패킹 → 이전 메시지들을 펼쳐서 전달
    # 새 HumanMessage를 마지막에 추가
    #
    # 예시:
    # history = [HumanMessage("안녕"), AIMessage("안녕하세요")]
    # [*history, HumanMessage("일정 추가해줘")]
    # = [HumanMessage("안녕"), AIMessage("안녕하세요"),
    #    HumanMessage("일정 추가해줘")]
    response = agent.invoke({
        "messages": [*history, HumanMessage(content=user_input)]
    })

    # 최종 AI 답변 추출
    # [-1]: 마지막 메시지 = Agent의 최종 답변
    ai_message = response["messages"][-1].content

    # ── 대화 이력 누적 ────────────────────────────────────
    # 현재 대화를 history에 추가
    # → 다음 요청 시 이전 대화 맥락 유지
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=ai_message))

    # JSONResponse: 딕셔너리를 JSON으로 변환해서 반환
    # 브라우저 JavaScript의 fetch()가 이 응답을 받아서 화면에 출력
    return JSONResponse({"reply": ai_message})

# ── GET /schedules ────────────────────────────────────────
# 브라우저 사이드바가 주기적으로 호출
# JSON 파일에서 직접 읽어서 반환
# → Agent를 거치지 않고 실제 저장 데이터를 그대로 반환
# → 채팅 응답과 사이드바가 항상 일치하도록 보장
@app.get("/schedules")
async def get_all_schedules():
    # JSONResponse: 일정 목록을 JSON으로 반환
    # 응답 형식: { "schedules": [...] }
    return JSONResponse({"schedules": load_schedules()})
