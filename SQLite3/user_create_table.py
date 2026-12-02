import sqlite3

conn = sqlite3.connect('user_dummy.db')
cur = conn.cursor()

sql_query = '''

    CREATE TABLE IF NOT EXISTS users_table (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        gender TEXT,
        age INTEGER,
        birth_date TEXT,
        phone TEXT,
        address TEXT
        )

'''

# 쿼리 실행
cur.execute(sql_query)

# 저장 및 닫기

conn.commit()
conn.close()

print("테이블이 성공적으로 생성됨")
