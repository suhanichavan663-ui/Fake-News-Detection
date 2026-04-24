import streamlit as st
import joblib

st.title("Fake News Detector")

st.write("App started...")  # DEBUG

try:
    vectorizer = joblib.load("vectorizer.jb")
    model = joblib.load("lr_model.jb")
    st.write("Model loaded!")  # DEBUG
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

news_input = st.text_area("News Article:")

if st.button("Check News"):
    st.write("Button clicked")  # DEBUG

    if news_input.strip():
        transform_input = vectorizer.transform([news_input])
        prediction = model.predict(transform_input)

        st.write("Prediction:", prediction)  # DEBUG

        if prediction[0] == 1:
            st.success("Real News")
        else:
            st.error("Fake News")
    else:
        st.warning("Enter text")