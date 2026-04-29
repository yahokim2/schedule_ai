# ============================================================
# Day 03 — Tool Calling Agent + JSON 영구 저장
# ============================================================
# 핵심 개념 1: @tool 데코레이터
#   일반 파이썬 함수를 LangChain Tool 객체로 변환
#   LLM이 docstring을 읽고 언제 이 Tool을 쓸지 스스로 판단
#   → Tool 품질 = docstring 품질
#
# 핵심 개념 2: Tool Calling Agent
#   LLM이 사용자 입력을 보고 필요한 Tool을 스스로 선택·실행
#   Day 02와 차이:
#   Day 02 → 개발자가 키워드로 직접 판단 ("추가" 있으면 저장)
#   Day 03 → LLM이 문맥을 파악해서 스스로 Tool 선택
#
# 핵심 개념 3: ReAct 패턴
#   Reasoning(추론) + Acting(행동) 반복
#   LLM이 "어떤 Tool을 써야 하나?" 추론 →
#   Tool 실행 → 결과 확인 → 다시 추론 → 최종 답변
#
# 핵심 개념 4: JSON 파일 영구 저장
#   Day 02의 리스트 저장(휘발성) → JSON 파일 저장(영구)
#   프로그램 종료 후 재시작해도 데이터 유지
# ============================================================

from dotenv import load_dotenv
import os
import json
from datetime import datetime
from langchain_openai import ChatOpenAI

# tool: 일반 함수를 LangChain Tool 객체로 변환하는 데코레이터
from langchain_core.tools import tool

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# create_react_agent: ReAct 패턴 기반 Agent 생성 함수
# LLM + Tools를 받아서 자율적으로 판단·실행하는 Agent 반환
# langgraph.prebuilt: LangGraph에서 제공하는 사전 구축 Agent
from langgraph.prebuilt import create_react_agent

load_dotenv()

# ── JSON 파일 경로 ────────────────────────────────────────
# Day 02: schedules = [] → 메모리(휘발성)
# Day 03: schedules.json → 파일(영구 저장)
SCHEDULE_FILE = "schedules.json"


# ── JSON 파일 입출력 함수 ─────────────────────────────────
def load_schedules() -> list:
    """JSON 파일에서 일정 목록을 불러옴
    파일이 없으면 빈 리스트 반환 (첫 실행 시)"""
    if os.path.exists(SCHEDULE_FILE):
        with open(SCHEDULE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_schedules(schedules: list):
    """일정 목록을 JSON 파일에 저장
    ensure_ascii=False: 한글이 깨지지 않도록 설정
    indent=2: 사람이 읽기 쉽게 들여쓰기 적용"""
    with open(SCHEDULE_FILE, "w", encoding="utf-8") as f:
        json.dump(schedules, f, ensure_ascii=False, indent=2)


# ── Tool 정의 ─────────────────────────────────────────────
# @tool 데코레이터의 역할:
# 1. 일반 함수 → LangChain Tool 객체로 변환
# 2. docstring → LLM이 읽는 Tool 설명서
#    LLM은 docstring만 보고 이 Tool을 언제 쓸지 판단
#    → docstring이 명확할수록 Tool 선택 정확도 향상
# 3. 타입 힌트(content: str) → LLM이 인자를 어떻게 채울지 파악

@tool
def add_schedule(content: str) -> str:
    """사용자의 일정을 추가합니다.
    사용 예: '내일 오후 2시 미팅 추가해줘', '목요일 운동 등록해줘'"""
    # 현재 일정 목록 불러오기
    schedules = load_schedules()

    # 새 일정 딕셔너리 구성
    # content: LLM이 추출한 일정 내용
    # created_at: 저장 시각 (자동 기록)
    schedules.append({
        "content": content,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    })

    # JSON 파일에 저장
    save_schedules(schedules)
    return f"✅ '{content}' 일정을 저장했습니다."


@tool
def get_schedules() -> str:
    """저장된 전체 일정 목록을 보여줍니다.
    사용 예: '전체 일정 알려줘', '일정 목록 보여줘'
    전체 조회가 필요할 때 사용합니다."""
    schedules = load_schedules()
    if not schedules:
        return "저장된 일정이 없습니다."

    result = "📅 저장된 일정 목록:\n"
    for i, s in enumerate(schedules, 1):
        # enumerate(schedules, 1): 1번부터 번호 시작
        result += f"{i}. {s['content']} (등록: {s['created_at']})\n"
    return result


@tool
def delete_schedule(index: int) -> str:
    """번호 하나의 일정만 삭제합니다. 반드시 하나씩만 삭제합니다.
    여러 개 삭제 요청 시 이 Tool을 번호마다 각각 따로 호출하세요.
    사용 예: '3번 삭제' → index=3 한 번만 호출
    '3번, 4번 삭제' → index=3 호출 후 index=4 별도 호출"""
    schedules = load_schedules()
    if not schedules:
        return "삭제할 일정이 없습니다."

    # 유효한 번호 범위 체크
    if index < 1 or index > len(schedules):
        return f"1~{len(schedules)} 사이의 번호를 입력해주세요."

    # pop(index-1): 리스트는 0부터 시작하므로 -1 보정
    deleted = schedules.pop(index - 1)
    save_schedules(schedules)
    return f"🗑️ '{deleted['content']}' 일정을 삭제했습니다."


# ── LLM 설정 ─────────────────────────────────────────────
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# ── Tools 리스트 ──────────────────────────────────────────
# @tool 데코레이터가 붙은 함수만 포함 가능
# Agent는 이 리스트를 보고 사용 가능한 Tool 목록을 파악
# LLM은 각 Tool의 docstring을 읽고 적절한 Tool을 선택
tools = [add_schedule, get_schedules, delete_schedule]

# ── Agent 생성 ────────────────────────────────────────────
# create_react_agent: ReAct 패턴 Agent 생성
# ReAct = Reasoning + Acting
#
# 동작 흐름:
# 사용자 입력
#     ↓
# LLM 추론: "어떤 Tool을 써야 하나?"
#     ↓
# Tool 선택 및 실행
#     ↓
# 결과 확인: "이걸로 충분한가?"
#     ↓
# 필요시 추가 Tool 실행 반복
#     ↓
# 최종 답변 생성
#
# Day 02와의 핵심 차이:
# Day 02 → chain.invoke() : 단방향 실행, 개발자가 로직 직접 작성
# Day 03 → agent.invoke() : LLM이 스스로 Tool 선택·실행
agent = create_react_agent(llm, tools)

# ── 대화 루프 ─────────────────────────────────────────────
print("=== 일정 관리 AI 비서 (3일차) ===")
print("종료하려면 'quit' 입력\n")

while True:
    user_input = input("나: ").strip()
    if user_input.lower() == "quit":
        break
    if not user_input:
        continue

    # ── Agent 실행 ────────────────────────────────────────
    # agent.invoke()에 messages 리스트 전달
    # HumanMessage: 현재 사용자 입력을 메시지 객체로 감싸서 전달
    #
    # Day 02: chain.invoke({"user_input": ..., "history": ...})
    # Day 03: agent.invoke({"messages": [HumanMessage(...)]})
    # → Agent가 내부적으로 ReAct 루프를 돌며 Tool 선택·실행
    response = agent.invoke({
        "messages": [HumanMessage(content=user_input)]
    })

    # ── 응답 추출 ─────────────────────────────────────────
    # response["messages"]: Agent가 처리한 전체 메시지 리스트
    # [-1]: 마지막 메시지 = 최종 AI 답변
    # .content: 메시지 객체에서 텍스트 추출
    ai_message = response["messages"][-1].content
    print(f"AI: {ai_message}\n")
