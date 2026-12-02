import os
import json
import chromadb
from chromadb.utils import embedding_functions

# ============================================================================
# 임베딩 모델 설정 — voice_phishing_rag.py 와 동일 모델 사용
# ============================================================================
EMBEDDING_MODEL = os.getenv("CHROMA_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)

# 1. ChromaDB 클라이언트 초기화 (로컬 파일로 저장)
# 저장 경로를 설정하면 DB가 유지
client = chromadb.PersistentClient(path="./Data/chroma_db")


# 2. 컬렉션(Collection) 생성 또는 가져오기 (Table과 유사)
#    ※ 반드시 동일한 embedding_function 을 지정해야 검색 시 벡터가 일치합니다.
collection = client.get_or_create_collection(
    name="MK_NEWS_VECTOR",              # 데이터 명세서 이름
    metadata={"hnsw:space": "cosine"},  # 벡터 유사도 계산 방식(코사인 유사도) 설정
    # embedding_function=embedding_fn,
)

# 3. JSON 파일 로드 및 데이터 전처리
def load_and_store_data(file_path):
    if not os.path.exists(file_path):
        print(f"파일을 찾을 수 없습니다: {file_path}")
        return

    with open(file_path, 'r', encoding='utf-8') as f:
        articles = json.load(f)

    ids = []
    documents = []
    metadatas = []

    for article in articles:
        # json 데이터 가지고 오기
        origin_id = article.get('idx') 
        title = article.get('title', 'No Title')
        body = article.get('body', '')
        date = article.get('date', '')
        category = article.get('category', 'General')
        url = article.get('url', '') # URL 추출

        # ID는 문자열이어야 하며 유니크해야 합니다.
        ids.append(str(origin_id))
        
        # 임베딩할 실제 텍스트 (기사 본문)
        # summary_text = body[:500]       # 기사 본문 앞에서 500자만 사용.
        documents.append(body)
        
        # 나중에 필터링을 위해 제목, 날짜 등을 메타데이터로 저장
        metadatas.append({
            "original_id": origin_id,       # INT
            "title": title,                 # STRING
            "published_at": date,           # STRING (명세서 이름 반영)
            "category": category,           # STRING
            "full_content": body,           # STRING (전체 원문)
            "url": url                      # STRING (기사 URL)
        })

    # 4. 데이터 저장 (자동으로 임베딩 벡터 생성됨)
    # 한 번에 너무 많은 데이터를 넣으면 메모리 오류가 날 수 있으므로, 
    # 실무에서는 배치(batch) 단위(예: 100개씩)로 끊어서 넣는 것을 권장합니다.
    if ids:
        try:
            collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            print(f"총 {len(ids)}개의 기사가 'MK_NEWS_VECTOR'에 저장되었습니다.")
        except Exception as e:
            print(f"저장 중 오류 발생 (중복 ID 등): {e}")


# # 데이터를 넣는 함수는 한번만 실행
json_path = './Data/news/보이스피싱_Article_2026-02-10.json'
load_and_store_data(json_path)


# 데이터 들어갔는지 확인
count = collection.count()
print(f"현재 저장된 문서 개수: {count}")



if count > 0:
    # 쿼리 테스트: '보이스피싱 예방'과 관련된 500자 요약본을 찾고, 전체 본문은 메타데이터에서 확인
    query_text = "보이스피싱 예방 사업"
    results = collection.query(
        query_texts=[query_text],
        n_results=1
    )
    
    print(f"\n--- '{query_text}' 검색 결과 ---")
    
    # 결과 파싱
    if results['ids']:
        doc_summary = results['documents'][0][0] # 벡터화된 500자 요약
        meta_info = results['metadatas'][0][0]   # 메타데이터 (전체 본문 포함)
        
        print(f"[제목] {meta_info['title']}")
        print(f"[카테고리] {meta_info['category']}")
        print(f"[작성일] {meta_info['published_at']}")
        print(f"[URL] {meta_info['url']}")
        print(f"[요약(Vector)] {doc_summary}...")
        print(f"[전체본문 길이] {len(meta_info['full_content'])}자")
    else:
        print("검색 결과가 없습니다.")

else:
    print("데이터가 없습니다. load_and_store_data 함수를 실행해주세요.")