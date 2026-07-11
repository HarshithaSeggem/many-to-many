import joblib
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =====================================
# Load Model and Tokenizer
# =====================================

model = load_model("models/model.keras")
tokenizer = joblib.load("models/tokenizer.pkl")

# =====================================
# Label Mapping
# =====================================

label_map = {
    0: "Positive",
    1: "Negative",
    2: "Neutral"
}

MAX_LEN = 10

# =====================================
# Prediction Function
# =====================================

def predict_sentiment(sentence):

    words = sentence.split()

    sequence = tokenizer.texts_to_sequences([sentence])

    sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post"
    )

    prediction = model.predict(sequence, verbose=0)

    prediction = np.argmax(prediction, axis=-1)[0]

    results = []

    for i, word in enumerate(words):

        label = label_map[prediction[i]]

        results.append((word, label))

    return results


# =====================================
# Test
# =====================================

if __name__ == "__main__":

    sentence = input("Enter a sentence: ")

    result = predict_sentiment(sentence)

    print("\nPrediction:\n")

    for word, sentiment in result:
        print(f"{word:<15} --> {sentiment}")