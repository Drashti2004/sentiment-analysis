import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download('stopwords')

# Load model and vectorizer
with open("model/sentiment_model.pkl", "rb") as f:
    model, vectorizer = pickle.load(f)

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text)
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

# Streamlit UI
st.set_page_config(page_title="Sentiment Analysis App")

st.title("🧠 Sentiment Analysis of Product Reviews")
st.write("Enter a product review and predict sentiment")

review = st.text_area("✍️ Enter your review here:")

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review!")
    else:
        cleaned = clean_text(review)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        if prediction.lower() == "positive":
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")