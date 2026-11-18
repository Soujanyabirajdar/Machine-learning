import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("exams.csv")
    df['average_score'] = (df['math score'] + df['reading score'] + df['writing score']) / 3
    df['performance'] = (df['average_score'] >= 70).astype(int)  # 1=High, 0=Low
    return df

df = load_data()

# Train models
@st.cache_resource
def train_models(df):
    X = df.drop(columns=['math score','reading score','writing score','average_score','performance'])
    y = df['performance']

    categorical = X.select_dtypes(include=['object']).columns
    preprocessor = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), categorical)]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    trained = {}
    for name, model in models.items():
        pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X, y)
        trained[name] = pipeline

    return trained

models = train_models(df)

# Streamlit UI
st.title("📊 Student Exam Performance Prediction")

tab1, tab2 = st.tabs(["🔮 Prediction", "📈 Insights"])

with tab1:
    st.write("Enter student details to predict performance (High/Low).")

    gender = st.selectbox("Gender", df['gender'].unique())
    race = st.selectbox("Race/Ethnicity", df['race/ethnicity'].unique())
    parent_edu = st.selectbox("Parental Education", df['parental level of education'].unique())
    lunch = st.selectbox("Lunch Type", df['lunch'].unique())
    prep = st.selectbox("Test Preparation", df['test preparation course'].unique())

    model_choice = st.selectbox("Select Model", list(models.keys()))

    if st.button("Predict"):
        student = pd.DataFrame([[gender, race, parent_edu, lunch, prep]],
                               columns=['gender','race/ethnicity','parental level of education','lunch','test preparation course'])
        prediction = models[model_choice].predict(student)[0]
        if prediction == 1:
            st.success(f"✅ Prediction ({model_choice}): High Performer")
        else:
            st.error(f"🚨 Prediction ({model_choice}): Low Performer")

with tab2:
    st.write("### Dataset Insights")

    # Average scores by parental education
    avg_scores = df.groupby('parental level of education')['average_score'].mean().sort_values()
    st.bar_chart(avg_scores)

    # Correlation heatmap
    st.write("### Correlation Heatmap")
    corr = df[['math score','reading score','writing score','average_score']].corr()
    fig, ax = plt.subplots()
    sns.heatmap(corr, annot=True, cmap="Blues", ax=ax)
    st.pyplot(fig)

    fig, ax = plt.subplots()
    sns.barplot(x='gender', y='average_score', data=df, ci=None, ax=ax)
    st.pyplot(fig)
