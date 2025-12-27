import streamlit as st
import joblib
import requests
from langdetect import detect
from googletrans import Translator

# Load ML components
vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")

translator = Translator()

# Google Fact Check API Key
API_KEY = "AIzaSyAYS8V_sTFbVS9M8RWJ2H0jGitA6pPeQIQ"

st.title("Fake News Detection System")
st.write("ML Prediction + Google Fact Check Verification")

news_text = st.text_area("Enter News Article (Any Language):", "")

def fact_check_google(query):
    url = (
        "https://factchecktools.googleapis.com/v1alpha1/claims:search"
        f"?query={query}&key={API_KEY}"
    )
    response = requests.get(url)
    return response.json()

if st.button("Check News"):
    if not news_text.strip():
        st.warning("Please enter some news text.")
        st.stop()

    # -------------------------
    # Language Detection
    # -------------------------
    lang = detect(news_text)

    if lang != "en":
        translated_text = translator.translate(
            news_text, src=lang, dest="en"
        ).text
        st.info(f"Detected Language: {lang}")
        st.write("🔁 Translated Text:")
        st.write(translated_text)
    else:
        translated_text = news_text

    # -------------------------
    # ML Prediction
    # -------------------------
    vector_input = vectorizer.transform([translated_text])
    ml_prediction = model.predict(vector_input)[0]

    if ml_prediction == 1:
        st.success("REAL")
    else:
        st.error("FAKE")

    # -------------------------
    # Google Fact Check
    # -------------------------
    st.write("Google Fact Check Result:")

    fact_result = fact_check_google(translated_text)

    if "claims" in fact_result:
        claim = fact_result["claims"][0]
        review = claim["claimReview"][0]

        st.write("**Claim:**", claim["text"])
        st.write("**Rating:**", review["textualRating"])
        st.write("**Source:**", review["publisher"]["name"])
        st.write("**URL:**", review["url"])

        # -------------------------
        # Final Decision Logic
        # -------------------------
        if ml_prediction == 0 and "False" in review["textualRating"]:
            st.error("✅ FINAL DECISION: FAKE (Confirmed)")
        elif ml_prediction == 1 and "True" in review["textualRating"]:
            st.success("✅ FINAL DECISION: REAL (Confirmed)")
        else:
            st.warning("⚠ Mixed Results – Needs Human Verification")

    else:
        st.warning("No fact-check record found on Google.")
        st.info("Final Decision based on ML Model only.")









