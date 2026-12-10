
import streamlit as st
import joblib
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Load vectorizer
vectorizer = joblib.load(MODEL_DIR / "vectorizer.pkl")

# Machine learning algorithms
models = {
    "Logistic Regression": "Logistic_Regression.pkl",
    "SVM": "SVM.pkl",
    "Random Forest": "Random_Forest.pkl",
    "KNN": "KNN.pkl"
}

# Webpage settings
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩"
)

st.title("📩 SMS Spam Detection System")
st.write("Check whether your SMS message is Spam or Normal.")

# Select algorithm
algorithm = st.selectbox(
    "Choose Algorithm",
    list(models.keys())
)

# Enter message
message = st.text_area("Enter your SMS message:")

# Check button
if st.button("Check Message"):

    if message.strip():

        model = joblib.load(MODEL_DIR / models[algorithm])

        message_vector = vectorizer.transform([message])

        prediction = model.predict(message_vector)[0]

        if prediction == 1:
            st.error("🚨 This is a SPAM message!")
        else:
            st.success("✅ This is a HAM (Normal) message!")

        st.write("Algorithm used:", algorithm)

    else:
        st.warning("Please enter a message.")
