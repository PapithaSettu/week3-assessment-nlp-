import re
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity

from gensim.models import Word2Vec
import gensim.downloader as api


# CLASSICAL NLP BASELINE AND EMBEDDINGS:

print("\n========== : NLP BASELINE ==========\n")


# STEP 1: CREATE LABELLED DATASET (400 TEXTS)

data_templates = {
    "Billing": [
        "I have a problem with my payment",
        "My invoice amount is incorrect",
        "I was charged twice for my order",
        "Please refund my payment",
        "My billing statement is wrong",
        "Payment failed but money deducted",
        "I need help with my transaction",
        "My refund has not arrived",
        "There is an extra charge on my account",
        "Please explain my bill"
    ],

    "Technical": [
        "My application is not working",
        "The website shows an error",
        "I cannot open the application",
        "The software keeps crashing",
        "I have a technical problem",
        "The page is loading very slowly",
        "My application stopped working",
        "I cannot upload my file",
        "The system is showing an error",
        "Please fix this technical issue"
    ],

    "Account": [
        "I cannot login to my account",
        "I forgot my password",
        "Please reset my account password",
        "My account is locked",
        "I cannot access my profile",
        "I want to update my account details",
        "My username is not working",
        "I need help with account settings",
        "Please verify my account",
        "I cannot sign in"
    ],

    "Delivery": [
        "My order has not arrived",
        "Where is my package",
        "My delivery is delayed",
        "I received the wrong product",
        "Please track my shipment",
        "The delivery person did not call",
        "My parcel is missing",
        "I want to cancel my delivery",
        "My order was delivered late",
        "Please update my delivery status"
    ]
}

texts = []
labels = []

variations = [
    "Please help me",
    "I need support",
    "This is urgent",
    "Kindly resolve this issue"
]

for category, sentences in data_templates.items():
    for sentence in sentences:
        for variation in variations:
            texts.append(sentence + ". " + variation)
            labels.append(category)

df = pd.DataFrame({
    "text": texts,
    "category": labels
})

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["category"].value_counts())

df.to_csv("task3_text_dataset.csv", index=False)


# STEP 2: TEXT CLEANING AND TOKENISATION:

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

def tokenize(text):
    return text.split()

df["tokens"] = df["clean_text"].apply(tokenize)

X = df["clean_text"]
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# STEP 3: TF-IDF + LOGISTIC REGRESSION

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

tfidf_model.fit(X_train, y_train)

tfidf_predictions = tfidf_model.predict(X_test)

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)
tfidf_f1 = f1_score(y_test, tfidf_predictions, average="macro")

print("\n========== TF-IDF BASELINE ==========")
print(f"Accuracy: {tfidf_accuracy:.4f}")
print(f"Macro F1: {tfidf_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, tfidf_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    tfidf_predictions,
    labels=tfidf_model.classes_
))


# STEP 4: TOP 10 IMPORTANT WORDS FOR EACH CLASS

vectorizer = tfidf_model.named_steps["tfidf"]
classifier = tfidf_model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()

print("\n========== TOP 10 IMPORTANT WORDS ==========")

for index, category in enumerate(classifier.classes_):
    top_indices = np.argsort(classifier.coef_[index])[-10:][::-1]

    print(f"\n{category}:")
    for i in top_indices:
        print(feature_names[i], round(classifier.coef_[index][i], 4))


# STEP 5: LOAD GLOVE VECTORS

# If GloVe download fails, train Word2Vec instead.

print("\n========== WORD EMBEDDINGS ==========")

try:
    print("Loading GloVe vectors...")
    word_vectors = api.load("glove-wiki-gigaword-50")
    print("GloVe vectors loaded successfully.")
    
except Exception as error:
    print("GloVe unavailable:", error)
    print("Training Word2Vec as fallback...")

    analogy_sentences = [
        "king man queen woman",
        "king is a man queen is a woman",
        "man woman king queen",
        "king queen prince princess",
        "man woman boy girl"
    ] * 100

    all_tokens = df["tokens"].tolist()
    all_tokens.extend([sentence.split() for sentence in analogy_sentences])

    w2v_model = Word2Vec(
        sentences=all_tokens,
        vector_size=50,
        window=5,
        min_count=1,
        workers=1,
        epochs=100,
        seed=42
    )

    word_vectors = w2v_model.wv
    print("Word2Vec training completed.")


# STEP 6: FIVE NEAREST WORDS FOR TWO WORDS

print("\n========== NEAREST WORDS ==========")

chosen_words = ["payment", "account"]

for word in chosen_words:
    if word in word_vectors:
        print(f"\n5 nearest words to '{word}':")
        for similar_word, score in word_vectors.most_similar(
            word, topn=5
        ):
            print(similar_word, round(score, 4))
    else:
        print(f"{word} not found in vocabulary.")


# STEP 7: KING - MAN + WOMAN ANALOGY

print("\n========== WORD ANALOGY ==========")

analogy_words = ["king", "man", "woman"]

if all(word in word_vectors for word in analogy_words):
    result = word_vectors.most_similar(
        positive=["king", "woman"],
        negative=["man"],
        topn=5
    )

    print("king - man + woman:")
    for word, score in result:
        print(word, round(score, 4))
else:
    print("Required analogy words are unavailable.")


# STEP 8: CREATE SENTENCE VECTORS BY AVERAGING WORD VECTORS

def sentence_vector(sentence, vectors, dimension=50):
    words = tokenize(sentence)

    word_list = [
        vectors[word]
        for word in words
        if word in vectors
    ]

    if len(word_list) == 0:
        return np.zeros(dimension)

    return np.mean(word_list, axis=0)


X_train_vectors = np.array([
    sentence_vector(text, word_vectors)
    for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text, word_vectors)
    for text in X_test
])

print("\nTraining vector shape:", X_train_vectors.shape)
print("Testing vector shape:", X_test_vectors.shape)


# STEP 9: LOGISTIC REGRESSION USING SENTENCE VECTORS

embedding_classifier = LogisticRegression(
    max_iter=1000,
    random_state=42
)

embedding_classifier.fit(X_train_vectors, y_train)

embedding_predictions = embedding_classifier.predict(
    X_test_vectors
)

embedding_accuracy = accuracy_score(
    y_test, embedding_predictions
)

embedding_f1 = f1_score(
    y_test,
    embedding_predictions,
    average="macro"
)

print("\n========== SENTENCE EMBEDDING RESULTS ==========")
print(f"Accuracy: {embedding_accuracy:.4f}")
print(f"Macro F1: {embedding_f1:.4f}")


# STEP 10: COMPARE BOTH METHODS

print("\n========== MODEL COMPARISON ==========")

comparison = pd.DataFrame({
    "Model": [
        "TF-IDF + Logistic Regression",
        "Word Embeddings + Logistic Regression"
    ],
    "Accuracy": [
        tfidf_accuracy,
        embedding_accuracy
    ],
    "Macro F1": [
        tfidf_f1,
        embedding_f1
    ]
})

print(comparison.to_string(index=False))

print("\n==========  COMPLETED ==========")