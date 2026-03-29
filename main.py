import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# CSV 파일 불러오기
data = pd.read_csv("data.csv")

# 입력 데이터와 정답 분리
X = data["text"]
y = data["label"]

# 텍스트를 숫자로 변환
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# 모델 학습
model = MultinomialNB()
model.fit(X_vectorized, y)

# 사용자 입력 받기
user_input = input("메시지를 입력하세요: ")

# 입력값 변환
user_vector = vectorizer.transform([user_input])

# 예측
prediction = model.predict(user_vector)

# 결과 출력
print("예측 결과:", prediction[0])
