# ============================================================
# Day 02 — 대화 메모리 + 일정 저장
# ============================================================
# 핵심 개념 1: ConversationMemory (대화 이력 관리)
#   LLM은 기본적으로 이전 대화를 기억하지 못함 (Stateless)
#   → history 리스트에 대화를 누적해서 매 요청마다 함께 전송
#   → 이전 대화를 기억하는 것처럼 동작하게 만드는 방식
#
# 핵심 개념 2: MessagesPlaceholder
#   프롬프트 템플릿 안에 대화 이력을 삽입하는 자리
#   → {history} 위치에 HumanMessage/AIMessage 리스트가 주입됨
#
# 핵심 개념 3: HumanMessage / AIMessage
#   LangChain의 메시지 객체
#   단순 문자열이 아닌 역할(role)이 포함된 구조화된 메시지
# ============================================================

from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI

# ChatPromptTemplate: 프롬프트 구조 정의
# MessagesPlaceholder: 프롬프트 안에 대화 이력을 삽입하는 슬롯
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.output_parsers import StrOutputParser

# HumanMessage: 사용자 발화를 담는 LangChain 메시지 객체
# AIMessage: AI 응답을 담는 LangChain 메시지 객체
# → 단순 문자열과 달리 role 정보가 포함되어 있어
#   LLM이 누가 말한 것인지 구분할 수 있음
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# ── LLM 설정 ─────────────────────────────────────────────
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# ── 일정 저장소 ───────────────────────────────────────────
# 단순 파이썬 리스트로 일정을 임시 저장
# 단점: 프로그램 종료 시 데이터 사라짐 (휘발성)
# → Day 03에서 JSON 파일로 영구 저장하도록 개선
schedules = []

# ── 프롬프트 템플릿 (대화 이력 포함) ─────────────────────
# Day 01과의 차이점:
# MessagesPlaceholder 추가 → 대화 이력 주입 슬롯
#
# 프롬프트 구조:
# [system 메시지]
# [이전 대화 이력] ← MessagesPlaceholder가 이 자리에 삽입
# [현재 사용자 입력]
#
# {schedules}: 저장된 일정을 시스템 프롬프트에 직접 주입
# → LLM이 현재 저장된 일정을 인식하고 답변 가능
prompt = ChatPromptTemplate.from_messages([
    ("system", """당신은 친절한 일정 관리 비서입니다.
사용자가 일정 추가를 요청하면 '✅ [일정내용] 저장했습니다.' 형식으로 답하세요.
사용자가 일정 조회를 요청하면 저장된 일정 목록을 알려주세요.
현재 저장된 일정: {schedules}"""),

    # MessagesPlaceholder: 대화 이력이 삽입되는 슬롯
    # variable_name: 나중에 invoke() 시 딕셔너리 키로 사용
    # → chain.invoke({"history": [메시지들...]}) 형태로 전달
    MessagesPlaceholder(variable_name="history"),

    # 현재 사용자 입력
    ("human", "{user_input}")
])

# ── LCEL 체인 구성 ────────────────────────────────────────
# Day 01과 동일한 파이프 구조
# 달라진 점: prompt에 MessagesPlaceholder가 추가되어
# invoke() 시 history 값도 함께 전달해야 함
chain = prompt | llm | StrOutputParser()

# ── 대화 이력 저장소 ──────────────────────────────────────
# LLM은 Stateless(무상태)이므로 직접 이력을 관리해야 함
# 매 대화마다 이 리스트를 프롬프트에 주입해서
# LLM이 이전 대화를 "기억"하는 것처럼 동작하게 만듦
#
# 구조: [HumanMessage("안녕"), AIMessage("안녕하세요"),
#        HumanMessage("일정 추가해줘"), AIMessage("저장했습니다"), ...]
history = []


def chat(user_input: str) -> str:
    # ── 키워드 기반 일정 저장 ─────────────────────────────
    # Day 02의 단순한 방식: 개발자가 키워드로 직접 판단
    # 단점: "등록", "넣어줘" 등 다양한 표현 대응 불가
    # → Day 03에서 LLM이 스스로 판단하는 @tool 방식으로 개선
    if any(keyword in user_input for keyword in ["추가", "등록", "저장"]):
        schedules.append(user_input)

    # ── 체인 실행 ─────────────────────────────────────────
    # invoke()에 세 가지 값을 전달:
    # 1. user_input: 현재 사용자 입력
    # 2. history: 누적된 대화 이력 (HumanMessage + AIMessage 리스트)
    # 3. schedules: 현재 저장된 일정 목록
    response = chain.invoke({
        "user_input": user_input,
        "history": history,
        # 저장된 일정이 없으면 "없음" 표시
        "schedules": schedules if schedules else "없음"
    })

    # ── 대화 이력 누적 ────────────────────────────────────
    # 현재 대화를 이력에 추가
    # HumanMessage: 사용자 발화 저장
    # AIMessage: AI 응답 저장
    # → 다음 대화 시 이 이력이 프롬프트에 삽입됨
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response))

    return response


# ── 대화 루프 ─────────────────────────────────────────────
# while True: 사용자가 quit 입력할 때까지 무한 반복
# → 터미널 기반 대화형 인터페이스
# → Day 05에서 FastAPI + HTML 웹앱으로 교체
print("=== 일정 관리 AI 비서 (2일차) ===")
print("종료하려면 'quit' 입력\n")

while True:
    user_input = input("나: ").strip()

    # 종료 명령 처리
    if user_input.lower() == "quit":
        break

    # 빈 입력 무시
    if not user_input:
        continue

    response = chat(user_input)
    print(f"AI: {response}\n")
