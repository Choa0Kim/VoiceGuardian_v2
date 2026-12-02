# 실행 방향
# 1. 네이버 API로 키워드 뉴스 기사 URL들 저장
# 2. 저장한 URL로 BeautifulSoup을 활용해 파싱
import sys
import os
import json
import time
import requests
import urllib.parse
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from datetime import date

# ----------------------------------------------------------------------------------------------------
# dotenv로 뉴스 데이터 api 설정
def load_info() -> dict[str, str]:
    '''
    dot_env에서 정보를 가지고 와서 헤더를 설정
    '''
    try:
        # .env 파일에서 필요 정보 로드
        load_dotenv()

        # os.environ.get()을 사용해 환경 변수에서 값 불러오기
        client_id = os.environ.get("NAVER_CLIENT_ID")
        client_secret = os.environ.get("NAVER_CLIENT_SECRET")

        # ⭐️ 3. [FIX] 키가 존재하는지 *반드시* 확인
        if not client_id or not client_secret:
            print("❌ [오류] .env 파일에 NAVER_CLIENT_ID 또는 NAVER_CLIENT_SECRET이 없습니다.")
            return {} # 👈 (422 오류 방지) 실패 시 빈 딕셔너리 반환

        # API 요청 헤더 설정
        headers = {
            "X-Naver-Client-Id": client_id,
            "X-Naver-Client-Secret": client_secret,
        }
        return headers
    
    # ⭐️ 4. [FIX] 'except:' 대신 구체적인 오류를 잡도록 수정
    except Exception as e:
        print(f"❌ [오류] load_info 함수 실행 중 예외 발생: {e}")
        return {} # 👈 (422 오류 방지) 실패 시 빈 딕셔너리 반환

# ----------------------------------------------------------------------------------------------------
# 네이버 API를 활용하여 URL 수집

def collect_link_with_naver_API(keyword:str, headers:dict[str, str], news_count:int=3) -> list[str]:
    '''
    사용자가 설정한 관심 분야에 따라 뉴스 기사 LINK를 수집
    
    Input: 
        - keywords: 사용자의 관심 분야 (List[str])
        - headers: Naver API 인증 헤더 (Dict[str, str])
        - news_count: 키워드당 수집할 'naver' 링크 목표 개수

    Use: 네이버 API
    
    Output:
        - 관심분야 별 뉴스 링크 리스트(Link[str])
    '''
    
    links = list()          # 최종 return 할 기사 링크 리스트
    display_count = 100     # 한번에 보여지는 기사 수

    print(f'{keyword}를 키워드로 네이버 뉴스 기사를 수집합니다!')

    # 한글 키워드를 URL에 적합한 ASCII코드로 변환
    encoded_keyword = urllib.parse.quote(keyword)    

    links_for_keyword = []              # 수집한 기사 URL을 저장할 리스트
    links_collected_enough = False      # 수집이 완료되었는지 확인하는 플래그 변수


    # 키워드를 바탕으로 뉴스 링크 수집
    for start_index in range(1, 1001, 100):
        
        # API 요청 URL 설정 (display와 start 값을 변수로 사용)
        api_url = f"https://openapi.naver.com/v1/search/news.json?query={encoded_keyword}&display={display_count}&start={start_index}&sort=sim"

        print(f"--- [API 요청] {start_index}번째부터 {display_count}개 수집 ---")

        # API 호출
        try:
            response = requests.get(api_url, headers=headers)
            
            if response.status_code == 200:
                news_data = response.json()
                items = news_data.get('items', [])
                
                if not items:
                    print("더 이상 수집할 기사가 없습니다.")
                    break
                
                for item in items:
                    if 'naver' in item['link']:
                        links_for_keyword.append(item['link'])

                        # 기사의 갯수가 200개 이상 되면 취소
                        if len(links_for_keyword) >= news_count:
                            links_collected_enough = True
                            break

                if links_collected_enough:
                    print(f"수집 목표({len(links_for_keyword)}개)에 도달하여 API 호출을 중단합니다.")
                    break
                    
            else:
                # 400 오류(SE02) 등이 발생하면 오류 메시지 출력 후 중단
                print(f"Error Code: {response.status_code}")
                print(f"Error Message: {response.text}")
                break

        except requests.exceptions.RequestException as e:
            print(f"An error occurred: {e}")
            break

        # 네이버 서버에 부담을 주지 않기 위해 요청 사이에 0.5초 대기
        time.sleep(0.5)
        

    print(f"\n--- [최종 수집 완료] ---")
    print(f"총 {len(links_for_keyword)}개의 기사 URL을 수집했습니다.")
    
    # 수집한 카테고리별 링크 반환
    links.extend(links_for_keyword)

    # 수집한 카테고리별 리스트를 반환
    return links

# ----------------------------------------------------------------------------------------------------
# 모은 URL로 본문 크롤링

def news_crawling(links:list[str], target_count:int=100)->list[dict[str, any]]:
    '''
    모은 뉴스 기사 링크를 바탕으로 뉴스 기사 본문 크롤링
    
    Input:
        - links: 앞서 수집한 뉴스 기사 링크들
        - target_count: 수집할 기사 수
        
    Output:
        - 크롤링 및 필터링이 완료된 기사 딕셔너리의 리스트
        [
            {'idx': 0, 'title': '...', 'body': '...'},
            {'idx': 1, 'title': '...', 'body': '...'}
        ]
    '''

    # 스크래핑용 헤더 (브라우저 위장)
    scraper_headers = {
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36")
    }

    # 모든 기사 데이터를 저장할 리스트
    all_articles_data = []

    # 링크 리스트들을 다시 반복 진행
    for url in links:
        
        if len(all_articles_data) >= target_count:
            print(f"  -> 목표 {target_count}개 달성. 키워드 크롤링을 종료합니다.")
            break

        # 뉴스 기사 본문 크롤링
        try:
            response = requests.get(url, headers=scraper_headers)   # requests로 HTML 소스 가져오기
            response.raise_for_status()                             # 오류 발생 시 예외 처리

            # BeautifulSoup으로 HTML 파싱
            soup = BeautifulSoup(response.text, "html.parser")

            # 사이트에 맞는 CSS 선택자로 본문 영역 찾기
            ### 네이버 본문 선택자: #dic_area  - 네이버 기사로 양식을 통일해서 쉽게 크롤링
            content_area = soup.select_one("#dic_area")
            title_area = soup.select_one("#title_area span")
            date_area = soup.select_one(".media_end_head_info_datestamp_time")


            # 본문 내역에서 추가 전처리
            if content_area and title_area and date_area:

                # 사진 부가 설명 제거
                unwanted_descriptions = content_area.select("em.img_desc")
                for tag in unwanted_descriptions:
                    tag.decompose()
                
                # 본문 텍스트 추출
                # .get_text()로 태그를 모두 제거하고 순수 텍스트만 가져옴
                article_date = date_area.get_text(strip=True)
                article_text = content_area.get_text(strip=True)
                article_title = title_area.get_text(strip=True)

                # 만약 본문 영역이 비어있고, 사진의 설명이 있으면, 본문 내용을 사진의 내용으로 바꿈
                if article_text == '' and unwanted_descriptions:
                    all_descs = [tag.get_text(strip=True) for tag in unwanted_descriptions]
                    article_text = " ".join(all_descs)



                # json 형태로 해당 정보들을 저장
                article_data = {
                    "idx"   : len(all_articles_data),
                    "date"  : article_date,
                    "title" : article_title,
                    "url"   : url,
                    "body"  : article_text
                }


                # 수집 기사에 항목 추가
                all_articles_data.append(article_data)
                print(f"  ✅ [수집 {len(all_articles_data)}] {article_title[:30]}...")
                
                
            else:
                print(f"  ❌ [패스] (파싱 실패) {url}")

            
            time.sleep(1) # (필수) 서버 예의

        except requests.exceptions.RequestException as e:
            print(f"HTTP 요청 오류: {e}")
        except Exception as e:
            print(f"오류 발생: {e}")

    return all_articles_data

# ----------------------------------------------------------------------------------------------------

def save_json(article_data, keyword):
    # 오늘 날짜
    today_str = date.today().strftime('%Y-%m-%d')
    output_filename = f'{keyword}_Article_{today_str}.json'
    
    # (폴더가 없다면 생성)
    output_dir = f'Data/news'
    os.makedirs(output_dir, exist_ok=True)
    output_filepath = os.path.join(output_dir, output_filename)

    print(f'{output_filepath}로 json 형식으로 기사들을 저장합니다.')


    try:
        with open(output_filepath, 'w', encoding='utf-8') as f:
            json.dump(article_data, f, ensure_ascii=False, indent=4)
            
        print(f"🎉 [저장 완료] 총 {len(article_data)}건의 기사가 {output_filepath} 파일에 저장되었습니다.")

    except IOError as e:
        print(f"파일 저장 중 오류 발생: {e}")

# ----------------------------------------------------------------------------------------------------


if __name__ == "__main__":
    my_api_info = load_info()

    news_links = collect_link_with_naver_API('보이스피싱', my_api_info, news_count=50)
    my_news = news_crawling(news_links)
    save_json(my_news, '보이스피싱')
    