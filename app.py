from flask import Flask, render_template, request, jsonify
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

# ===============================
# LOAD TRAINED MODEL & VECTORIZER
# ===============================
with open("model/sentiment_model.pkl", "rb") as f:
    model, vectorizer = pickle.load(f)

# ===============================
# NLP PREPROCESSING SETUP
# ===============================
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words
    ]
    return " ".join(words)

# ===============================
# ROUTES
# ===============================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    review = data.get("review", "").strip()

    if not review:
        return jsonify({"sentiment": "neutral"})

    # Clean & vectorize
    cleaned = clean_text(review)
    vect = vectorizer.transform([cleaned])

    # Predict sentiment
    sentiment = model.predict(vect)[0]

    return jsonify({"sentiment": sentiment})

# ===============================
# RUN SERVER
# ===============================
if __name__ == "__main__":
    app.run(debug=True)