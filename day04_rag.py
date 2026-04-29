# ============================================================
# Day 04 - RAG (Retrieval-Augmented Generation)
# ============================================================
# 핵심 개념 1: RAG (검색 증강 생성)
#   LLM이 답변할 때 외부 데이터를 검색해서 참고하는 방식
#   "도서관에서 관련 책을 찾아서 읽고 답변하는 것"과 같은 원리
#
#   RAG 3단계:
#   1. Indexing  : 데이터를 벡터로 변환해서 DB에 저장
#   2. Retrieval : 질문과 유사한 데이터를 검색
#   3. Generation: 검색 결과를 LLM 프롬프트에 주입해서 답변 생성
#
# 핵심 개념 2: Embedding (임베딩)
#   텍스트를 숫자 배열(벡터)로 변환하는 과정
#   의미가 비슷한 텍스트는 벡터 공간에서 가까운 위치에 배치
#   예: "미팅"과 "회의"는 벡터가 비슷 -> 유사도 높음
#
# 핵심 개념 3: FAISS (벡터 DB)
#   Facebook AI Research에서 만든 벡터 유사도 검색 라이브러리
#   임베딩된 벡터들을 저장하고 빠르게 검색
#   similarity_search(): 질문 벡터와 가장 유사한 벡터 top-k 반환
#
# 핵심 개념 4: search_schedule Tool (RAG Tool)
#   Day 03의 get_schedules(전체 조회)와 다른 점:
#   get_schedules -> 전체 목록을 그냥 반환 (브루트 포스)
#   search_schedule -> 질문과 관련된 것만 벡터 검색으로 추출 (RAG)
#   -> 일정이 100개, 1000개가 되어도 관련된 것만 찾아냄
# ============================================================

from dotenv import load_dotenv
import os
import json
from datetime import datetime
from langchain_openai import ChatOpenAI

# OpenAIEmbeddings: OpenAI의 임베딩 모델
# 텍스트 -> 1536차원 벡터로 변환 (text-embedding-ada-002 기본)
# 의미가 비슷한 텍스트일수록 코사인 유사도가 높음
from langchain_openai import OpenAIEmbeddings

# FAISS: 벡터 DB (로컬 파일로 저장/불러오기 가능)
# from_texts(): 텍스트 리스트를 임베딩 후 인덱스 생성
# save_local(): 인덱스를 로컬 파일로 저장
# load_local(): 저장된 인덱스를 불러오기
# similarity_search(): 쿼리와 유사한 문서 top-k 반환
from langchain_community.vectorstores import FAISS

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent

load_dotenv()

# -- 파일 경로 ------------------------------------------------
SCHEDULE_FILE = "schedules.json"
# FAISS 인덱스 저장 폴더
# 저장 시 index.faiss, index.pkl 두 파일 생성
FAISS_INDEX = "schedules_faiss"


# -- JSON 저장/불러오기 ---------------------------------------
def load_schedules() -> list:
    if os.path.exists(SCHEDULE_FILE):
        with open(SCHEDULE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_schedules(schedules: list):
    with open(SCHEDULE_FILE, "w", encoding="utf-8") as f:
        json.dump(schedules, f, ensure_ascii=False, indent=2)


# -- 임베딩 모델 초기화 ---------------------------------------
# OpenAIEmbeddings: 텍스트를 벡터로 변환하는 모델
# 이 객체가 FAISS에 텍스트 저장 시와 검색 시 모두 사용됨
# -> 저장할 때와 검색할 때 반드시 동일한 임베딩 모델 사용해야 함
embeddings = OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENAI_API_KEY")
)


# -- FAISS 인덱스 관리 함수 -----------------------------------
def save_faiss(texts: list):
    """텍스트 목록을 벡터화해서 FAISS 인덱스에 저장

    RAG의 Indexing 단계:
    텍스트 -> OpenAIEmbeddings -> 벡터 -> FAISS 인덱스 저장

    from_texts(): 텍스트 리스트를 받아
    1. 각 텍스트를 임베딩 모델로 벡터화
    2. 벡터를 FAISS 인덱스에 추가
    3. 원본 텍스트도 함께 저장 (검색 결과 반환용)
    """
    if not texts:
        return
    vectorstore = FAISS.from_texts(texts, embeddings)
    vectorstore.save_local(FAISS_INDEX)


def search_faiss(query: str, k: int = 3) -> list:
    """질문과 유사한 일정 k개를 벡터 검색으로 반환

    RAG의 Retrieval 단계:
    질문 -> 벡터화 -> FAISS 유사도 검색 -> 관련 일정 top-k 반환

    similarity_search():
    1. query를 임베딩 모델로 벡터화
    2. FAISS 인덱스에서 코사인 유사도 계산
    3. 유사도 높은 순으로 k개 반환

    k=3: 상위 3개만 반환
    -> LLM 프롬프트 토큰 절약 + 관련성 높은 것만 주입
    """
    if not os.path.exists(FAISS_INDEX):
        return []
    vectorstore = FAISS.load_local(
        FAISS_INDEX,
        embeddings,
        # allow_dangerous_deserialization: pickle 파일 역직렬화 허용
        # 로컬에서 직접 만든 파일이므로 안전
        allow_dangerous_deserialization=True,
    )
    results = vectorstore.similarity_search(query, k=k)
    # results: Document 객체 리스트
    # page_content: Document에서 원본 텍스트 추출
    return [r.page_content for r in results]


def rebuild_faiss():
    """JSON 파일 기준으로 FAISS 인덱스 전체 재구성

    일정이 추가/삭제될 때마다 호출
    -> JSON 파일(원본 데이터)과 FAISS 인덱스(벡터 DB) 동기화 유지

    실무에서는 대용량 데이터의 경우
    전체 재구성 대신 증분 업데이트 방식을 사용
    """
    schedules = load_schedules()
    if schedules:
        texts = [s["content"] for s in schedules]
        save_faiss(texts)


# -- Tool 정의 -----------------------------------------------
@tool
def add_schedule(content: str) -> str:
    """사용자의 일정을 추가하고 벡터 DB에 저장합니다.
    사용 예: '내일 오후 2시 미팅 추가해줘'"""
    schedules = load_schedules()
    schedules.append(
        {
            "content": content,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
    )
    save_schedules(schedules)
    # 일정 추가 후 FAISS 인덱스 재구성
    # -> 새로 추가된 일정이 벡터 검색에 포함되도록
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
    result = "📅 저장된 일정 목록:\n"
    for i, s in enumerate(schedules, 1):
        result += f"{i}. {s['content']} (등록: {s['created_at']})\n"
    return result


@tool
def delete_schedule(index: int) -> str:
    """번호 하나의 일정만 삭제합니다. 반드시 하나씩만 삭제합니다.
    여러 개 삭제 요청 시 번호마다 각각 따로 호출하세요.
    사용 예: '3번 삭제' -> index=3 한 번만 호출"""
    schedules = load_schedules()
    if not schedules:
        return "삭제할 일정이 없습니다."
    if index < 1 or index > len(schedules):
        return f"1~{len(schedules)} 사이의 번호를 입력해주세요."
    deleted = schedules.pop(index - 1)
    save_schedules(schedules)
    # 일정 삭제 후 FAISS 인덱스 재구성
    # -> 삭제된 일정이 벡터 검색에서도 제거되도록
    rebuild_faiss()
    return f"🗑️ '{deleted['content']}' 일정을 삭제했습니다."


@tool
def search_schedule(query: str) -> str:
    """특정 키워드나 주제로 관련 일정을 벡터 검색합니다.
    사용 예: '병원 관련 일정 있어?', '이번 주 회의 일정 찾아줘'
    전체 조회가 아닌 특정 내용을 찾을 때 사용합니다.

    [RAG의 핵심 Tool]
    get_schedules(전체 조회)와 다른 점:
    - get_schedules: 전체 목록 반환 (일정이 많아질수록 비효율)
    - search_schedule: 질문과 관련된 것만 벡터 유사도로 추출
    """
    # RAG의 Retrieval 단계 실행
    results = search_faiss(query, k=3)
    if not results:
        return "관련된 일정을 찾을 수 없습니다."

    # RAG의 Generation 단계 준비
    # 검색 결과를 문자열로 조합해서 반환
    # -> Agent가 이 결과를 LLM 프롬프트에 주입해서 최종 답변 생성
    result = f"🔍 '{query}' 관련 일정:\n"
    for i, r in enumerate(results, 1):
        result += f"{i}. {r}\n"
    return result


# -- LLM + Agent 구성 ----------------------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=os.getenv("OPENAI_API_KEY"),
)

# Day 03 대비 search_schedule Tool 추가
# -> RAG 기반 유사도 검색 기능 추가
tools = [add_schedule, get_schedules, delete_schedule, search_schedule]

# 시스템 프롬프트: Agent 행동 규칙 강제
# LLM이 대화 이력 참조 대신 반드시 Tool을 호출하도록 지시
# -> Day 05 튜닝에서 발견한 문제 해결
from langchain_core.messages import SystemMessage

system_message = """당신은 일정 관리 비서입니다.
반드시 다음 규칙을 따르세요:
1. 일정 조회 시 반드시 get_schedules Tool을 호출하세요.
2. 일정 삭제 시 반드시 delete_schedule Tool을 호출하세요.
3. 일정 검색 시 반드시 search_schedule Tool을 호출하세요.
4. 절대로 Tool 호출 없이 일정 관련 답변을 하지 마세요."""

agent = create_react_agent(llm, tools, prompt=system_message)

# 앱 시작 시 FAISS 인덱스 재구성
# -> JSON 파일과 벡터 DB 동기화
rebuild_faiss()

# -- 대화 루프 -----------------------------------------------
print("=== 일정 관리 AI 비서 (4일차 RAG) ===")
print("종료하려면 'quit' 입력\n")

while True:
    user_input = input("나: ").strip()
    if user_input.lower() == "quit":
        break
    if not user_input:
        continue

    response = agent.invoke({
        "messages": [HumanMessage(content=user_input)]
    })

    ai_message = response["messages"][-1].content
    print(f"AI: {ai_message}\n")
