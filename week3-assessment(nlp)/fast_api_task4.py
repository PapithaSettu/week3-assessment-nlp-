import os
import json
import torch

from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# 1. Folder paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_model")

# 2. Create FastAPI app
app = FastAPI(title="DistilBERT Text Classification API")

# 3. Load model and tokenizer once
print("Loading saved model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

# 4. Load label mapping
with open(
    os.path.join(MODEL_PATH, "label_mapping.json"),
    "r"
) as file:
    label_data = json.load(file)

id2label = label_data["id2label"]

print("Model loaded successfully!")


# 5. Request validation
class PredictionRequest(BaseModel):
    text: str = Field(min_length=1)


# 6. POST prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)

    confidence, predicted_class = torch.max(
        probabilities, dim=1
    )

    label = id2label[str(predicted_class.item())]

    return {
        "label": label,
        "confidence": round(confidence.item(), 4)
    }