import streamlit as st
import pandas as pd
import joblib

model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

st.title('Heart Stroke Prediction By Soujanya')
st.markdown('Provide the following details:')

age = st.slider('Age', 0, 100, 25)
sex = st.selectbox('Sex', ['M', 'F'])
chest_pain = st.selectbox("chest_pain_type", ["ATA", "NAP", "TA", "ASY"])
RestingBP = st.number_input("Resting Blood Pressure (mmHg)", 80, 200, 120)
cholesterol = st.number_input("cholesterol (mg/dl)", 100, 400, 200)
fasting_BS = st.selectbox("fasting_Blood_sugar>120mg/dl", [0, 1])
resting_ECG = st.selectbox("resting_ECG", ["Normal", "ST", "LVH"])
max_HR = st.slider("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise reduced angina", ["Y", "N"])
oldpeak = st.number_input("oldpeak", 0.0, 10.0, 1.0)
st_slope = st.selectbox("ST_slope", ["UP", "flat", "down"])

if st.button('predict'):
    raw_input = {
        'Age': age,
        'RestingBP': RestingBP,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_BS,
        'MaxHR': max_HR,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ECG: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    # Add any missing one-hot columns as 0
    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns to match training data
    input_df = input_df[columns]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error('The patient is likely to have a heart stroke.')
    else:
        st.success('The patient is not likely to have a heart stroke.')