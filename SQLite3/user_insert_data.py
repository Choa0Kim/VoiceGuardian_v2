import sqlite3
import random
from faker import Faker

# DB 연결
conn = sqlite3.connect('user_dummy.db')
cur = conn.cursor()

# Faker 설정
fake = Faker('ko_KR')
user_data_list = []

# 더미데이터 생성 - 100개
for _ in range(100):
    name = fake.name()
    gender = random.choice(['M', 'F'])
    age = random.randint(20, 60)
    birth_date = fake.date_between(start_date='-60y', end_date='-20y').strftime('%Y-%m-%d')
    phone = fake.phone_number()
    address = fake.address()
    
    user_data_list.append((name, gender, age, birth_date, phone, address))

# 4. 데이터 삽입
sql = '''
    INSERT INTO users_table (name, gender, age, birth_date, phone, address) 
    VALUES (?, ?, ?, ?, ?, ?)
'''

cur.executemany(sql, user_data_list)

# 5.
conn.commit()
conn.close()

print(f"user_dummy.db 파일의 users_table에 {len(user_data_list)}명의 데이터 저장")