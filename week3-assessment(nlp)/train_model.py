import os
import json
import time
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

# 1. Configuration
MODEL_NAME = "distilbert-base-uncased"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "task3_text_dataset.csv")
SAVE_PATH = os.path.join(BASE_DIR, "saved_model")

TEXT_COLUMN = "text"
LABEL_COLUMN = "category"

# 2. Load dataset
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna()
df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)

# 3. Encode labels
label_encoder = LabelEncoder()

df["labels"] = label_encoder.fit_transform(df[LABEL_COLUMN])

num_labels = len(label_encoder.classes_)

id2label = {
    i: label for i, label in enumerate(label_encoder.classes_)
}

label2id = {
    label: i for i, label in id2label.items()
}

print("Number of classes:", num_labels)
print("Classes:", label_encoder.classes_)

# 4. Split dataset
train_df, val_df = train_test_split(
    df[[TEXT_COLUMN, "labels"]],
    test_size=0.2,
    random_state=42,
    stratify=df["labels"]
)

train_dataset = Dataset.from_pandas(
    train_df.reset_index(drop=True)
)

val_dataset = Dataset.from_pandas(
    val_df.reset_index(drop=True)
)

# 5. Load tokenizer
print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples[TEXT_COLUMN],
        truncation=True,
        padding="max_length",
        max_length=128
    )

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True
)

train_dataset = train_dataset.remove_columns([TEXT_COLUMN])
val_dataset = val_dataset.remove_columns([TEXT_COLUMN])

# 6. Load classification model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id
)

# 7. Evaluation metrics
def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = logits.argmax(axis=-1)

    accuracy = accuracy_score(labels, predictions)

    f1 = f1_score(
        labels,
        predictions,
        average="macro"
    )

    return {
        "accuracy": accuracy,
        "f1": f1
    }

# 8. Training configuration
training_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "training_output"),
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=10,
    report_to="none"
)

# 9. Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# 10. Fine-tuning
print("\nStarting DistilBERT fine-tuning...")

start_time = time.time()

trainer.train()

training_time = time.time() - start_time

# 11. Evaluate model
start = time.time()
trainer.predict(val_dataset)
inference_time = time.time() - start
print("Inference time:", round(inference_time, 2), "seconds")
print("\nEvaluating model...")

results = trainer.evaluate()

print("\n========== MODEL RESULTS ==========")

print("Accuracy:", results["eval_accuracy"])
print("Macro F1:", results["eval_f1"])
print("Training time:", round(training_time, 2), "seconds")

# 12. Save model and tokenizer
os.makedirs(SAVE_PATH, exist_ok=True)

trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

# Save label mapping
with open(
    os.path.join(SAVE_PATH, "label_mapping.json"),
    "w"
) as file:
    json.dump(
        {
            "id2label": {
                str(k): v for k, v in id2label.items()
            },
            "label2id": label2id
        },
        file,
        indent=4
    )

print("\nModel and tokenizer saved successfully!")
print("Saved location:", SAVE_PATH)