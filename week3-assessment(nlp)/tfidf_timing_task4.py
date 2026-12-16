import os
import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "task3_text_dataset.csv")

TEXT_COLUMN = "text"
LABEL_COLUMN = "category"

df = pd.read_csv(DATA_PATH)
df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna()

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df[LABEL_COLUMN]
)

# Training time (vectorizer + model)
start = time.time()
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_df[TEXT_COLUMN])
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, train_df[LABEL_COLUMN])
train_time = time.time() - start

# Inference time (on the same test set)
start = time.time()
X_test = vectorizer.transform(test_df[TEXT_COLUMN])
preds = clf.predict(X_test)
infer_time = time.time() - start

print("\n========== TF-IDF + LOGISTIC REGRESSION ==========")
print("Accuracy:", round(accuracy_score(test_df[LABEL_COLUMN], preds), 4))
print("Macro F1:", round(f1_score(test_df[LABEL_COLUMN], preds, average="macro"), 4))
print("Training time:", round(train_time, 4), "seconds")
print("Inference time:", round(infer_time, 4), "seconds")