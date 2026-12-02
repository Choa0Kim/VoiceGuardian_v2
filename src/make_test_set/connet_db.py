import sqlite3


def connect_db():

    # 1. DB 연결
    con = sqlite3.connect('./SQLite3/user_dummy.db')

    try:
        # 2. 커서 생성
        cursor = con.cursor()
        
        # 3. 데이터 조회
        cursor.execute("SELECT * FROM users_table;")
        result = cursor.fetchall()
        return result

    except sqlite3.Error as e:
        print(f"에러 발생: {e}")
        return None

    finally:
        # 3. 연결 종료 (에러가 나더라도 무조건 실행됨)
        if con:
            con.close()
            print("DB 연결이 종료되었습니다.")