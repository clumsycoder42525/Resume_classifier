import streamlit as st
import pickle
import re

with open("resume_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^a-z ]', '', text)
    return text

st.title("AI Resume Screening System")
st.caption("Check resume suitability for Data / ML roles using Machine Learning")

resume_text = st.text_area(
    "Paste Resume Text",
    height=220,
    placeholder="Paste your resume content here..."
)

threshold = 0.5

if st.button("Predict"):
    if resume_text.strip() == "":
        st.warning("Please enter your resume content")
    else:
        cleaned = clean_text(resume_text)
        vector = tfidf.transform([cleaned])
        prob_not_fit = model.predict_proba(vector)[0][1]
        prob_fit = 1 - prob_not_fit
        prediction = 1 if prob_fit >= threshold else 0
        st.subheader("Result")

        st.progress(prob_fit)

        if prediction == 1:
            st.success(" FIT for Data / ML Role")
            st.write(f"**Confidence:** {prob_fit:.2f}")
        else:
            st.error(" NOT FIT for Data / ML Role")
            st.write(f"**Confidence:** {prob_not_fit:.2f}")

