import pandas as pd

# Load dataset
df = pd.read_csv("dataset/train.csv")

# Display basic information
print("=" * 50)
print("Dataset Loaded Successfully!")
print("=" * 50)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSample Sentence:")
print(df.loc[0, "sentence"])

print("\nCorresponding Labels:")
print(df.loc[0, "labels"])
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/train.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Lists to store processed data
sentences = []
labels = []

for i in range(len(df)):
    sentence = df.loc[i, "sentence"].split()
    label = df.loc[i, "labels"].split()

    # Check if number of words == number of labels
    if len(sentence) != len(label):
        print(f"\nMismatch at row {i}")
        print("Sentence:", sentence)
        print("Labels :", label)
        continue

    sentences.append(sentence)
    labels.append(label)

print("\nTotal Valid Sentences:", len(sentences))

print("\nFirst Sentence:")
print(sentences[0])

print("\nFirst Labels:")
print(labels[0])
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("dataset/train.csv")

sentences = []
labels = []

for i in range(len(df)):
    sentence = df.loc[i, "sentence"].split()
    label = df.loc[i, "labels"].split()

    if len(sentence) == len(label):
        sentences.append(sentence)
        labels.append(label)

# ----------------------------
# Convert list of words back to sentence
# ----------------------------
sentence_text = [" ".join(sentence) for sentence in sentences]

# ----------------------------
# Tokenizer
# ----------------------------
tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(sentence_text)

word_index = tokenizer.word_index

print("=" * 50)
print("Vocabulary Size:", len(word_index))
print("=" * 50)

print("\nFirst 20 Words in Vocabulary:\n")

for word, index in list(word_index.items())[:20]:
    print(f"{word} ---> {index}")
    import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("dataset/train.csv")

sentences = []
labels = []

for i in range(len(df)):
    sentence = df.loc[i, "sentence"].split()
    label = df.loc[i, "labels"].split()

    if len(sentence) == len(label):
        sentences.append(sentence)
        labels.append(label)

# ----------------------------
# Convert sentence list into text
# ----------------------------
sentence_text = [" ".join(sentence) for sentence in sentences]

# ----------------------------
# Tokenization
# ----------------------------
tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(sentence_text)

# Convert sentences into integer sequences
X = tokenizer.texts_to_sequences(sentence_text)

print("=" * 50)
print("Before Padding")
print("=" * 50)

print(X[0])
print(X[1])

# ----------------------------
# Padding
# ----------------------------
MAX_LEN = 10

X = pad_sequences(
    X,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

print("\n" + "=" * 50)
print("After Padding")
print("=" * 50)

print(X[0])
print(X[1])

print("\nShape of Input Data:", X.shape)
import pandas as pd
import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("dataset/train.csv")

sentences = []
labels = []

for i in range(len(df)):
    sentence = df.loc[i, "sentence"].split()
    label = df.loc[i, "labels"].split()

    if len(sentence) == len(label):
        sentences.append(sentence)
        labels.append(label)

# ----------------------------
# Tokenize Sentences
# ----------------------------
sentence_text = [" ".join(s) for s in sentences]

tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(sentence_text)

X = tokenizer.texts_to_sequences(sentence_text)

MAX_LEN = 10

X = pad_sequences(
    X,
    maxlen=MAX_LEN,
    padding="post"
)

# ----------------------------
# Label Mapping
# ----------------------------
label_map = {
    "Positive": 0,
    "Negative": 1,
    "Neutral": 2
}

print("\nLabel Mapping")
print(label_map)

# ----------------------------
# Convert Labels to Numbers
# ----------------------------
y = []

for label_sequence in labels:

    temp = []

    for label in label_sequence:
        temp.append(label_map[label])

    y.append(temp)

# Pad labels

y = pad_sequences(
    y,
    maxlen=MAX_LEN,
    padding="post",
    value=2      # Neutral
)

# Convert into One-Hot Encoding

y = np.array([
    to_categorical(sequence, num_classes=3)
    for sequence in y
])

print("\nInput Shape :", X.shape)
print("Output Shape:", y.shape)

print("\nFirst Encoded Label Sequence")

print(y[0])
import pandas as pd
import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, TimeDistributed, Dense, Dropout

# =====================================
# Load Dataset
# =====================================

df = pd.read_csv("dataset/train.csv")

sentences = []
labels = []

for i in range(len(df)):
    sentence = df.loc[i, "sentence"].split()
    label = df.loc[i, "labels"].split()

    if len(sentence) == len(label):
        sentences.append(sentence)
        labels.append(label)

# =====================================
# Tokenize Sentences
# =====================================

sentence_text = [" ".join(s) for s in sentences]

tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(sentence_text)

X = tokenizer.texts_to_sequences(sentence_text)

MAX_LEN = 10

X = pad_sequences(
    X,
    maxlen=MAX_LEN,
    padding="post"
)

# =====================================
# Encode Labels
# =====================================

label_map = {
    "Positive": 0,
    "Negative": 1,
    "Neutral": 2
}

y = []

for label_sequence in labels:

    temp = []

    for label in label_sequence:
        temp.append(label_map[label])

    y.append(temp)

y = pad_sequences(
    y,
    maxlen=MAX_LEN,
    padding="post",
    value=2
)

y = np.array([
    to_categorical(seq, num_classes=3)
    for seq in y
])

# =====================================
# Build Many-to-Many LSTM
# =====================================

VOCAB_SIZE = len(tokenizer.word_index) + 1

model = Sequential()

model.add(
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=128,
        input_length=MAX_LEN
    )
)

model.add(
    LSTM(
        128,
        return_sequences=True
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    TimeDistributed(
        Dense(
            64,
            activation="relu"
        )
    )
)

model.add(
    TimeDistributed(
        Dense(
            3,
            activation="softmax"
        )
    )
)

# =====================================
# Compile Model
# =====================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# Model Summary
# =====================================

model.summary()
from sklearn.model_selection import train_test_split
import joblib
# =====================================
# Split Dataset
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# =====================================
# Train Model
# =====================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32,
    verbose=1
)

# =====================================
# Evaluate Model
# =====================================

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Loss :", loss)
print("Test Accuracy :", accuracy)

# =====================================
# Save Model
# =====================================

model.save("models/model.keras")

joblib.dump(
    tokenizer,
    "models/tokenizer.pkl"
)

print("\nModel Saved Successfully!")
print("Tokenizer Saved Successfully!")