import streamlit as st
import pandas as pd
from predict import predict_sentiment

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Word-Level Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

# -------------------------------
# Title
# -------------------------------
st.title("😊 Word-Level Sentiment Analysis using Many-to-Many LSTM")

st.write(
    """
This application predicts the **sentiment of every word**
in a sentence using a Many-to-Many LSTM model.
"""
)

# -------------------------------
# User Input
# -------------------------------
sentence = st.text_area(
    "Enter a sentence",
    height=120,
    placeholder="Example: I love this phone"
)

# -------------------------------
# Predict
# -------------------------------
if st.button("Predict Sentiment"):

    if sentence.strip() == "":
        st.warning("Please enter a sentence.")
    else:

        prediction = predict_sentiment(sentence)

        result = pd.DataFrame(
            prediction,
            columns=["Word", "Sentiment"]
        )

        st.success("Prediction Completed!")

        st.dataframe(result, use_container_width=True)

        st.subheader("Word-wise Prediction")

        for word, sentiment in prediction:

            if sentiment == "Positive":
                st.markdown(
                    f"🟢 **{word}** → Positive"
                )

            elif sentiment == "Negative":
                st.markdown(
                    f"🔴 **{word}** → Negative"
                )

            else:
                st.markdown(
                    f"⚪ **{word}** → Neutral"
                )

        csv = result.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Result",
            csv,
            file_name="prediction.csv",
            mime="text/csv"
        )