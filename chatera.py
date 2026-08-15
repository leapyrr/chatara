import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df=pd.read_csv("Mental_Health_FAQ.csv") # load dataset (.csv)

# building tf-idf matrix
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix= vectorizer.fit_transform(df['Questions'])

# question and answer process using loop
while True:
    user_question = input("Ask me something: ")
    if user_question.lower() == "quit":
        break
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, tfidf_matrix)
    best_match_index = similarities.argmax()
    if similarities.max() > 0.3:
        print(df['Answers'][best_match_index])
    else:
        print("I'm sorry, I don't know the answer to that.")

