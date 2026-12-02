from connet_db import connect_db
import pandas as pd
import random
import json


# DB에서 유저 더미 데이터 가져오기
result = connect_db()

# 데이터를 DataFrame으로 변환
df = pd.DataFrame(result, columns=["id", "name", "gender", "age", "birthdate", "phone", "address"])
df.drop(columns=["id"], inplace=True)


# 개인정보가 들어가 있는 자연어 템플릿
PII_TEMPLATES = [
    {
        "template": "제 이름은 {name}이고 전화번호는 {phone}입니다.",
        "pii_types": ["NAME", "PHONE"]
    },
    {
        "template": "{birthdate}생 {name}입니다.",
        "pii_types": ["BIRTHDATE", "NAME"]
    },
    {
        "template": "주소는 {address}입니다.",
        "pii_types": ["ADDRESS"]
    },
    {
        "template": "저는 {age}살 {gender}이고 {phone}로 연락 주세요.",
        "pii_types": ["AGE", "GENDER", "PHONE"]
    },
    {
        "template": "{name}인데요, 집은 {address}에 있습니다.",
        "pii_types": ["NAME", "ADDRESS"]
    }
]
# 개인정보가 없는 자연어 템플릿
NON_PII_TEMPLATES = [
    "개인정보는 여기서 말씀드릴 수 없습니다.",
    "계좌번호는 이미 등록된 걸로 알고 있습니다.",
    "본인 인증은 완료했습니다.",
    "전화번호는 이전과 동일합니다.",
    "인증번호는 전달하지 말라고 들었습니다.",
    "본인 확인은 이미 완료했습니다.",
    "개인정보는 통화로 말씀드리기 어렵습니다.",
    "이전과 동일하게 처리해 주세요.",
    "정보는 시스템에 등록되어 있을 겁니다.",
    "지금은 개인정보를 제공할 수 없습니다."
]


# 행 데이터를 사용자 딕셔너리로 변환
def row_to_user_dict(row):

    return {
        "name": row["name"],
        "gender": row["gender"],
        "age": row["age"],
        "birthdate": row["birthdate"],
        "phone": row["phone"],
        "address": row["address"]
    }


# 개인정보가 포함된 데이터 제작
def generate_pii_sentence_from_df(df):
    # 랜덤하게 한 행을 뽑아 Series로 변환
    row = df.sample(1).iloc[0]
    # 딕셔너리 형태로 변환
    user = row_to_user_dict(row)

    # 랜덤 템플릿 선택
    tpl = random.choice(PII_TEMPLATES)
    text = tpl["template"].format(**user)


    return {
        "text": text,
        "contains_pii": 1,  # 1인 경우 개인정보가 포함
        "pii_types": tpl["pii_types"]
    }

# 개인정보 미포함 데이터 제작
def generate_non_pii_sentence():
    return {
        "text": random.choice(NON_PII_TEMPLATES),
        "contains_pii": 0,  # 0인 경우 개인정보가 미포함
        "pii_types": []
    }


# 전체 학습 데이터 셋 제작
def generate_dataset_from_dataframe(df, num_samples=1000, pii_ratio=0.7, seed=42):
    # 재현성을 위해 seed 설정
    random.seed(seed)
    dataset = []

    # 랜덤하게 pii_ratio 비율로 개인정보 포함/미포함 샘플 생성
    for _ in range(num_samples):

        # 랜덤하게 pii_ratio 비율로 개인정보 포함/미포함 샘플 생성
        if random.random() < pii_ratio:
            # 0.7 확률로 개인정보 포함 샘플 생성
            sample = generate_pii_sentence_from_df(df)

        else:
            # 0.3 확률로 개인정보 미포함 샘플 생성
            sample = generate_non_pii_sentence()

        # 생성된 샘플을 데이터셋에 추가
        dataset.append(sample)


    # 최종 데이터셋을 리턴
    return dataset


# 데이터 생성
data = generate_dataset_from_dataframe(df)

# JSON 파일로 저장
with open("./Data/voice_phishing_train_test_set.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)