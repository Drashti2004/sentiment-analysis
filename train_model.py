import os
import pandas as pd
import re
import pickle
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

print("===== TRAINING STARTED =====")

print("Current working directory:")
print(os.getcwd())

print("\nFiles in current directory:")
print(os.listdir())

print("\nChecking dataset path...")
if not os.path.exists("dataset/reviews.csv"):
    print("❌ ERROR: dataset/reviews.csv NOT FOUND")
    exit()
else:
    print("✅ dataset/reviews.csv FOUND")

nltk.download("stopwords")
nltk.download("wordnet")

df = pd.read_csv("dataset/reviews.csv")

print("\nDataset loaded successfully")
print("Shape:", df.shape)
print("Sentiment distribution:")
print(df["sentiment"].value_counts())

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in stop_words
    ]
    return " ".join(words)

df["cleaned_review"] = df["review"].apply(clean_text)

vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df["cleaned_review"])
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n===== MODEL EVALUATION =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

os.makedirs("model", exist_ok=True)

with open("model/sentiment_model.pkl", "wb") as f:
    pickle.dump((model, vectorizer), f)

print("\n✅ MODEL SAVED SUCCESSFULLY")
print("===== TRAINING FINISHED =====")