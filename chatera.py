import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df=pd.read_csv("Mental_Health_FAQ.csv")

vectorizer = TfidfVectorizer()

tfidf_matrix= vectorizer.fit_transform(df['Questions'])
user_question = input("Ask me something: ")
user_vector = vectorizer.transform([user_question])
similarities = cosine_similarity(user_vector, tfidf_matrix)
best_match_index = similarities.argmax()
print(df['Answers'][best_match_index])

