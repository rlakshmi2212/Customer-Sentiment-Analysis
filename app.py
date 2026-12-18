import streamlit as st
import pickle
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

model = pickle.load(
    open("best_model.pkl","rb")
)

tfidf = pickle.load(
    open("tfidf.pkl","rb")
)

encoder = pickle.load(
    open("label_encoder.pkl","rb")
)
import nltk
nltk.download('stopwords')
stop_words = set(
    stopwords.words('english')
)

lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

st.title("🛍️ Customer Review Sentiment Analysis")

st.write(
    "Analyze customer reviews using NLP and Machine Learning."
)

review = st.text_area(
    "Enter Customer Review"
)

if st.button("Predict"):

    if len(review.strip()) < 3:

        st.warning(
            "Please enter a valid review."
        )

    else:

        cleaned = clean_text(review)

        vector = tfidf.transform(
            [cleaned]
        )

        prediction = model.predict(
            vector
        )

        sentiment = encoder.inverse_transform(
            prediction
        )[0]

        if sentiment == "Positive":
            st.success(
                f"😊 {sentiment}"
            )

        elif sentiment == "Negative":
            st.error(
                f"😡 {sentiment}"
            )

        else:
            st.warning(
                f"😐 {sentiment}"
            )
