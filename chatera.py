import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# loads dataset from .csv file into pandas dataframe
def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

# gets best answer for the question using cosine similarity
def get_answer(question,df,vectorizer,tfidf_matrix):
    user_vector = vectorizer.transform([question])
    similarities = cosine_similarity(user_vector, tfidf_matrix)
    best_match_index = similarities.argmax()
    if similarities.max() > 0.3: # checks if the highest similarity score meets the confidence threshold
        return df['Answers'][best_match_index]
    else:
        return "I'm sorry, I don't know the answer to that."
    
df= load_data("Mental_Health_FAQ.csv") # load dataset

# building tf-idf matrix
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix= vectorizer.fit_transform(df['Questions'])

# question and answer process using loop
while True:
    user_question = input("Ask me something: ")
    if user_question.lower() == "quit":
        break
    
    answer = get_answer(user_question, df, vectorizer, tfidf_matrix)
    print(answer)


