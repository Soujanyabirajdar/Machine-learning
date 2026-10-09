import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

# Download NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("fake_news_dataset.csv")
    df['clean_text'] = df['text'].fillna("").apply(clean_text)
    return df

# Train models
@st.cache_resource
def train_models(df):
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['label']

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    for name, model in models.items():
        model.fit(X, y)

    return models, vectorizer

# Streamlit UI
st.title("📰 Fake News Detection App (ML Models)")

st.write("Choose a model and enter news text to check if it's **Fake** or **Real**.")

df = load_data()
models, vectorizer = train_models(df)

# Dropdown for model selection
model_choice = st.selectbox("Select Model:", list(models.keys()))

user_input = st.text_area("Paste your news text here:")

if st.button("Predict"):
    if user_input.strip() != "":
        cleaned = clean_text(user_input)
        features = vectorizer.transform([cleaned])
        prediction = models[model_choice].predict(features)[0]
        if prediction == 1:
            st.error(f"🚨 Prediction ({model_choice}): **Fake News**")
        else:
            st.success(f"✅ Prediction ({model_choice}): **Real News**")
    else:
        st.warning("Please enter some text to analyze.")
