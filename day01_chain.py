# ============================================================
# Day 01 — LangChain LCEL 기본 체인
# ============================================================
# 핵심 개념: LCEL (LangChain Expression Language)
# 파이프 연산자(|)로 컴포넌트를 연결하는 LangChain 표준 문법
# 데이터가 왼쪽에서 오른쪽으로 흐르며 각 단계를 통과함
# ============================================================

from dotenv import load_dotenv
import os

# LangChain OpenAI 연동 모듈
# ChatOpenAI: GPT 모델을 LangChain 인터페이스로 래핑한 클래스
from langchain_openai import ChatOpenAI

# 프롬프트 템플릿 모듈
# ChatPromptTemplate: system/human 역할을 분리해서 프롬프트를 구조화
from langchain_core.prompts import ChatPromptTemplate

# 출력 파서 모듈
# StrOutputParser: LLM이 반환하는 AIMessage 객체에서 텍스트만 추출
from langchain_core.output_parsers import StrOutputParser

# .env 파일에서 환경변수(API 키 등) 로드
load_dotenv()

# ── LLM 설정 ─────────────────────────────────────────────
# ChatOpenAI: OpenAI의 Chat Completion API를 호출하는 LangChain 래퍼
# model: 사용할 GPT 모델 지정 (gpt-4o-mini = 저렴하고 빠른 모델)
# temperature: 창의성 조절 (0=일정한 답변, 1=창의적 답변, 0.7=균형)
# openai_api_key: .env에서 불러온 API 인증 키
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# ── 프롬프트 템플릿 정의 ──────────────────────────────────
# ChatPromptTemplate: LLM에게 보낼 메시지 구조를 정의
# from_messages(): role(역할)과 content(내용) 쌍으로 메시지 구성
#
# "system": LLM의 역할과 행동 방식을 지정하는 시스템 메시지
#           → 면접관이 "당신은 누구입니까?"에 해당하는 설정
#
# "human": 실제 사용자 입력이 들어오는 자리
#          {user_input}: 런타임에 실제 값으로 대체되는 플레이스홀더
prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 친절한 일정 관리 비서입니다. 사용자의 일정을 도와주세요."),
    ("human", "{user_input}")
])

# ── LCEL 체인 구성 ────────────────────────────────────────
# LCEL (LangChain Expression Language)의 핵심 문법
# 파이프(|) 연산자로 컴포넌트를 연결 → 데이터가 순서대로 흐름
#
# 흐름:
# 1. prompt   : {user_input}을 받아 system+human 메시지 조합
# 2. llm      : 조합된 메시지를 OpenAI API에 전송 → AIMessage 반환
# 3. parser   : AIMessage 객체에서 순수 텍스트(str)만 추출
#
# 이 구조가 RAG, Agent 등 모든 LangChain 파이프라인의 기본 뼈대
chain = prompt | llm | StrOutputParser()

# ── 체인 실행 ─────────────────────────────────────────────
# chain.invoke(): 체인을 실행하는 메서드
# 딕셔너리로 프롬프트 템플릿의 변수에 값을 주입
# {user_input} → "내일 오후 2시에 팀 미팅 일정 추가해줘" 로 대체됨
test_inputs = [
    "내일 오후 2시에 팀 미팅 일정 추가해줘",
    "이번 주 일정 관리 팁을 알려줘",
]

for user_input in test_inputs:
    print(f"\n[질문] {user_input}")
    # invoke(): 동기 실행 (결과가 나올 때까지 대기)
    # stream(): 스트리밍 실행 (토큰 단위로 실시간 출력) - 추후 학습
    print(f"[답변] {chain.invoke({'user_input': user_input})}")
    print("-" * 50)
