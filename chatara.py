import textwrap
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# loads dataset from .csv file into pandas dataframe
def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

# gets best answer for the question using cosine similarity
def get_answer(question, df, vectorizer, tfidf_matrix):
    user_vector = vectorizer.transform([question])
    similarities = cosine_similarity(user_vector, tfidf_matrix)
    best_match_index = similarities.argmax()
    if similarities.max() > 0.3: # checks if the highest similarity score meets the confidence threshold
        raw_answer = df['Answers'][best_match_index]
        
        # Clean up dirty HTML tags from the web scraping dataset
        clean_answer = raw_answer.replace('/p>', '').replace('<p>', '').replace('</p>', '').strip()
        
        # Wrap long text nicely so lines don't run off screen
        formatted_answer = textwrap.fill(clean_answer, width=80)
        return formatted_answer
    else:
        return "I'm sorry, I don't know the answer to that."

df = load_data("Mental_Health_FAQ.csv") # load dataset

# building tf-idf matrix
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['Questions'])

# question and answer process using loop
print("\n--- Ask me something! (Type 'quit' to exit) ---\n")
while True:
    user_question = input("User: ")
    if user_question.lower() == "quit":
        print("Chatara: Goodbye!")
        break
    
    answer = get_answer(user_question, df, vectorizer, tfidf_matrix)
    print(f"\nChatara:\n{answer}")



