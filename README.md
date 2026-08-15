# Chatara
A lightweight, retrieval-based FAQ chatbot built in Python using TF-IDF and Cosine Similarity.

Chatara answers questions based on a knowledge base of any given FAQ data via .csv file. It processes questions using TF-IDF vectorization and matches user queries with the most relevant stored question using Cosine Similarity.

## Installation:
1. **Clone repository**
``` bash
git clone https://github.com/leapyrr/chatara.git
cd chatara
```

2. **Install dependencies**
``` bash
pip install -r requirements.txt
```

3. **Download Dataset**
- Download **Mental_Health_FAQ.csv** from [Kaggle](https://www.kaggle.com/datasets/narendrageek/mental-health-faq-for-chatbot)

- Place downloaded CSV in the same directory as your Python script.

4. **Run the chatbot**
``` bash
python3 chatara.py
```

