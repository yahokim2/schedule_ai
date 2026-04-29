# ============================================================
# app_v2.py — 멀티 Agent + 날짜 파싱 개선
# ============================================================
# 변경 사항:
# 1. 멀티 Agent 구조 (LangGraph StateGraph)
#    - Supervisor Agent : 사용자 입력 → 적합한 Agent 라우팅
#    - 일정 관리 Agent  : 추가 / 조회 / 삭제
#    - 일정 검색 Agent  : RAG 유사도 검색
#    - 일정 추천 Agent  : 빈 시간 분석 + 추천 (신규)
#
# 2. 날짜 파싱 개선
#    - LLM이 자연어 날짜를 실제 날짜로 변환
#    - "다음주 수요일" → "2026/05/06 수요일"
#    - 오전/오후 자동 표시
# ============================================================

from dotenv import load_dotenv
import os
import json
from datetime import datetime, timedelta
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# LangGraph StateGraph: 멀티 Agent 워크플로우 정의
# StateGraph: 노드(Agent)와 엣지(흐름)로 구성된 그래프
# START/END: 그래프 시작/종료 노드
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent

# TypedDict: 그래프 상태(State) 정의에 사용
# Annotated: 상태 필드 타입 힌트
from typing import TypedDict, Annotated
import operator

load_dotenv()

# ── FastAPI 설정 ─────────────────────────────────────────
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ── 파일 경로 ────────────────────────────────────────────
SCHEDULE_FILE = "schedules.json"
FAISS_INDEX   = "schedules_faiss"

# ── 대화 이력 ────────────────────────────────────────────
history = []

# ── JSON 저장/불러오기 ───────────────────────────────────
def load_schedules() -> list:
    if os.path.exists(SCHEDULE_FILE):
        with open(SCHEDULE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_schedules(schedules: list):
    with open(SCHEDULE_FILE, "w", encoding="utf-8") as f:
        json.dump(schedules, f, ensure_ascii=False, indent=2)

# ── 임베딩 모델 ──────────────────────────────────────────
embeddings = OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# ── FAISS 관리 ───────────────────────────────────────────
def rebuild_faiss():
    schedules = load_schedules()
    if schedules:
        texts = [s["content"] for s in schedules]
        vs = FAISS.from_texts(texts, embeddings)
        vs.save_local(FAISS_INDEX)

def search_faiss(query: str, k: int = 3) -> list:
    if not os.path.exists(FAISS_INDEX):
        return []
    vs = FAISS.load_local(
        FAISS_INDEX, embeddings,
        allow_dangerous_deserialization=True
    )
    results = vs.similarity_search(query, k=k)
    return [r.page_content for r in results]

# ── LLM 초기화 ───────────────────────────────────────────
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# ── 날짜 파싱 함수 ───────────────────────────────────────
# 자연어 날짜 표현을 실제 날짜 문자열로 변환
# "다음주 수요일 오후 3시 회의" → "2026/05/06 수요일 오후 3시 회의"
def parse_date_with_llm(content: str) -> str:
    """Python이 날짜 완전 계산 후 LLM에 전달"""
    today = datetime.now()
    weekday_kor = ["월", "화", "수", "목", "금", "토", "일"]

    # 이번 주 월요일 계산
    this_monday = today - timedelta(days=today.weekday())

    # 이번 주 / 다음 주 전체 날짜 명시적으로 계산
    date_table = {}
    for i in range(7):
        # 이번 주
        d = this_monday + timedelta(days=i)
        key = f"이번주{weekday_kor[i]}"
        date_table[key] = d.strftime(f"%Y/%m/%d {weekday_kor[i]}요일")
        # 다음 주
        d2 = this_monday + timedelta(days=7+i)
        key2 = f"다음주{weekday_kor[i]}"
        date_table[key2] = d2.strftime(f"%Y/%m/%d {weekday_kor[i]}요일")

    # 오늘/내일/모레
    date_table["오늘"] = today.strftime(
        f"%Y/%m/%d {weekday_kor[today.weekday()]}요일")
    date_table["내일"] = (today + timedelta(days=1)).strftime(
        f"%Y/%m/%d {weekday_kor[(today.weekday()+1)%7]}요일")
    date_table["모레"] = (today + timedelta(days=2)).strftime(
        f"%Y/%m/%d {weekday_kor[(today.weekday()+2)%7]}요일")

    # 날짜표 문자열 생성
    table_str = "\n".join([f"{k} = {v}" for k, v in date_table.items()])

    prompt = ChatPromptTemplate.from_messages([
        ("system", f'''아래 날짜표를 보고 일정 내용의 날짜를 변환하세요.
절대 직접 계산하지 말고 반드시 아래 표에서 찾아서 그대로 사용하세요.

=== 날짜표 (Python이 계산한 정확한 값) ===
{table_str}

변환 규칙:
1. 날짜를 YYYY/MM/DD 요일 형식으로 맨 앞에 추가
2. 시간 앞에 오전/오후 반드시 표시
   - 1~11시 = 오전 (미표시 시)
   - 12~23시 = 오후
   - 저녁/밤 = 오후
3. 날짜 특정 불가 = 오늘 날짜 사용
4. 원본에서 날짜/요일/시간 표현은 반드시 제거
   예) "다음주 월요일 9시" → 제거
   예) "내일 오후 3시" → 제거
   예) "이번주 수요일" → 제거
5. 변환된 결과만 출력. 설명 없이.

변환 예시:
입력: "다음주 월요일 9시 양천창업센터 특강"
출력: "2026/05/04 월요일 오전 9시 양천창업센터 특강"

입력: "내일 오후 3시 팀 미팅"
출력: "2026/04/30 목요일 오후 3시 팀 미팅"

입력: "이번주 금요일 저녁 7시 친구 약속"
출력: "2026/05/01 금요일 오후 7시 친구 약속"'''),
        ("human", "{content}")
    ])

    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"content": content}).strip()

# ============================================================
# Tool 정의
# ============================================================

@tool
def add_schedule(content: str) -> str:
    """사용자의 일정을 추가합니다.
    사용 예: '내일 오후 2시 미팅 추가해줘'
    반드시 한 번만 호출하세요. 중복 호출 금지."""
    parsed_content = parse_date_with_llm(content)

    schedules = load_schedules()

    # 중복 저장 방지: 동일 내용 이미 있으면 저장 안 함
    existing = [s["content"] for s in schedules]
    if parsed_content in existing:
        return f"⚠️ '{parsed_content}' 일정이 이미 존재합니다."

    schedules.append({
        "content": parsed_content,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    })
    save_schedules(schedules)
    rebuild_faiss()
    return f"✅ '{parsed_content}' 일정을 저장했습니다."

@tool
def get_schedules() -> str:
    """저장된 전체 일정 목록을 보여줍니다.
    사용 예: '전체 일정 알려줘', '일정 목록 보여줘'
    반드시 이 Tool을 호출하세요. 대화 이력으로 답하지 마세요."""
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
    여러 개 삭제 요청 시 번호마다 각각 따로 호출하세요."""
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
    사용 예: '병원 관련 일정 있어?', '회의 일정 찾아줘'
    전체 조회가 아닌 특정 내용을 찾을 때 사용합니다."""
    results = search_faiss(query, k=3)
    if not results:
        return "관련 일정을 찾을 수 없습니다."
    result = f"🔍 '{query}' 관련 일정:\n"
    for i, r in enumerate(results, 1):
        result += f"{i}. {r}\n"
    return result

@tool
def recommend_schedule(request: str) -> str:
    """빈 시간을 분석해서 일정을 추천합니다.
    사용 예: '이번 주 운동할 시간 추천해줘', '내일 미팅 잡기 좋은 시간은?'
    일정 추천이 필요할 때 사용합니다."""
    # 현재 저장된 일정 불러오기
    schedules = load_schedules()
    today = datetime.now()
    today_str = today.strftime("%Y/%m/%d")
    weekday_kor = ["월", "화", "수", "목", "금", "토", "일"]
    today_weekday = weekday_kor[today.weekday()]

    schedule_list = "\n".join(
        [f"- {s['content']}" for s in schedules]
    ) if schedules else "저장된 일정 없음"

    # LLM에게 빈 시간 분석 + 추천 요청
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""오늘은 {today_str} ({today_weekday}요일)입니다.

현재 저장된 일정:
{schedule_list}

위 일정을 참고해서 사용자 요청에 맞는 빈 시간을 추천해주세요.

추천 규칙:
1. 기존 일정과 겹치지 않는 시간 추천
2. 구체적인 날짜와 시간 제안 (YYYY/MM/DD 요일 오전/오후 N시)
3. 2~3개 옵션 제시
4. 이유도 간단히 설명"""),
        ("human", "{request}")
    ])

    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({"request": request})
    return f"💡 일정 추천:\n{result}"

# ============================================================
# LangGraph 멀티 Agent 구성
# ============================================================

# ── 그래프 상태 정의 ─────────────────────────────────────
# StateGraph에서 노드 간에 공유되는 데이터 구조
# messages: 전체 대화 메시지 누적 리스트
# operator.add: 메시지가 덮어쓰지 않고 누적되도록 설정
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    next: str  # 다음에 실행할 노드 이름

# ── 개별 Agent 생성 ──────────────────────────────────────

# 일정 관리 Agent: 추가 / 조회 / 삭제 담당
manager_agent = create_react_agent(
    llm,
    [add_schedule, get_schedules, delete_schedule],
    prompt="""당신은 일정 관리 전담 Agent입니다.
절대적 규칙:
1. add_schedule은 반드시 1번만 호출하세요. 절대 중복 호출 금지.
2. 일정 추가 요청이 1개면 Tool 호출도 정확히 1번만 합니다.
3. Tool 호출 후 결과가 나오면 즉시 답변하고 종료하세요.
4. 조회 시 반드시 get_schedules Tool을 호출하세요."""
)

# 일정 검색 Agent: RAG 유사도 검색 담당
searcher_agent = create_react_agent(
    llm,
    [search_schedule, get_schedules],
    prompt="""당신은 일정 검색 전담 Agent입니다.
반드시 search_schedule Tool을 호출해서 검색하세요.
키워드나 주제로 관련 일정을 찾아드립니다."""
)

# 일정 추천 Agent: 빈 시간 분석 + 추천 담당
recommender_agent = create_react_agent(
    llm,
    [recommend_schedule, get_schedules],
    prompt="""당신은 일정 추천 전담 Agent입니다.
반드시 recommend_schedule Tool을 호출하세요.
현재 일정을 분석해서 빈 시간에 새 일정을 추천합니다."""
)

# ── Supervisor (라우터) ───────────────────────────────────
# 사용자 입력을 분석해서 어느 Agent에게 맡길지 결정
def supervisor(state: AgentState) -> AgentState:
    """사용자 입력 분석 → 적합한 Agent로 라우팅"""
    messages = state["messages"]
    last_message = messages[-1].content

    today = datetime.now()
    today_str = today.strftime("%Y/%m/%d")

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""오늘은 {today_str}입니다.
사용자 입력을 분석해서 아래 중 하나만 출력하세요.

manage   : 일정 추가, 조회, 삭제 요청
search   : 특정 키워드로 일정 검색 요청
recommend: 빈 시간 분석, 일정 추천 요청

판단 기준:
- "추가", "등록", "저장", "삭제", "전체 일정" → manage
- "찾아줘", "있어?", "검색" → search
- "추천", "언제가 좋을까", "빈 시간", "잡아줘" → recommend

반드시 manage / search / recommend 중 하나만 출력하세요."""),
        ("human", "{input}")
    ])

    chain = prompt | llm | StrOutputParser()
    decision = chain.invoke({"input": last_message}).strip().lower()

    # 예외 처리: 예상치 못한 값이면 manage로 기본 처리
    if decision not in ["manage", "search", "recommend"]:
        decision = "manage"

    return {"messages": messages, "next": decision}

# ── Agent 노드 함수 ───────────────────────────────────────
def run_manager(state: AgentState) -> AgentState:
    """일정 관리 Agent 실행"""
    result = manager_agent.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}

def run_searcher(state: AgentState) -> AgentState:
    """일정 검색 Agent 실행"""
    result = searcher_agent.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}

def run_recommender(state: AgentState) -> AgentState:
    """일정 추천 Agent 실행"""
    result = recommender_agent.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}

# ── 라우팅 함수 ──────────────────────────────────────────
def route(state: AgentState) -> str:
    """supervisor 결과에 따라 다음 노드 결정"""
    return state["next"]

# ── StateGraph 구성 ──────────────────────────────────────
# LangGraph의 핵심: 노드와 엣지로 워크플로우 정의
workflow = StateGraph(AgentState)

# 노드 추가: 각 함수를 그래프의 노드로 등록
workflow.add_node("supervisor",  supervisor)
workflow.add_node("manager",     run_manager)
workflow.add_node("searcher",    run_searcher)
workflow.add_node("recommender", run_recommender)

# 엣지 추가: 노드 간 흐름 정의
# START → supervisor: 항상 supervisor부터 시작
workflow.add_edge(START, "supervisor")

# supervisor → 조건 분기
# route() 함수가 반환하는 값에 따라 다음 노드 결정
workflow.add_conditional_edges(
    "supervisor",
    route,
    {
        "manage":    "manager",
        "search":    "searcher",
        "recommend": "recommender"
    }
)

# 각 Agent → END: 실행 완료 후 종료
workflow.add_edge("manager",     END)
workflow.add_edge("searcher",    END)
workflow.add_edge("recommender", END)

# 그래프 컴파일: 실행 가능한 앱으로 변환
multi_agent = workflow.compile()

# 서버 시작 시 FAISS 재구성
rebuild_faiss()

# ============================================================
# API 엔드포인트
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_input = data.get("message", "").strip()

    if not user_input:
        return JSONResponse({"reply": "메시지를 입력해주세요."})

    # ── 멀티 Agent 실행 ───────────────────────────────────
    # multi_agent.invoke(): StateGraph 전체 실행
    # supervisor → 분기 → 해당 Agent → END
    result = multi_agent.invoke({
        "messages": [*history, HumanMessage(content=user_input)],
        "next": ""
    })

    ai_message = result["messages"][-1].content

    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=ai_message))

    return JSONResponse({"reply": ai_message})

@app.get("/schedules")
async def get_all_schedules():
    return JSONResponse({"schedules": load_schedules()})
