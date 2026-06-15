import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from preprocess import clean_text


# =========================
# LOAD MODEL
# =========================

model = load_model(
    "model/hate_speech_bilstm.keras"
)

with open(
    "model/tokenizer.pkl",
    "rb"
) as f:
    tokenizer = pickle.load(f)


# =========================
# LOAD DATA
# =========================

df = pd.read_csv(
    "data/hate_speech.csv"
)

df["text"] = df["text"].apply(
    clean_text
)

df["label"] = df["label"].map({
    "nothate": 0,
    "hate": 1
})


# =========================
# TOKENIZE
# =========================

MAX_LEN = 50

sequences = tokenizer.texts_to_sequences(
    df["text"]
)

X = pad_sequences(
    sequences,
    maxlen=MAX_LEN,
    padding="post"
)

y = df["label"]


# =========================
# SAME SPLIT AS TRAINING
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# PREDICT
# =========================

pred = model.predict(X_test)

pred = (pred > 0.5).astype(int)


# =========================
# METRICS
# =========================

print(
    classification_report(
        y_test,
        pred
    )
)