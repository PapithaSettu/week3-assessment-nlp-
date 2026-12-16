from transformers import AutoTokenizer, pipeline

MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\n========== TOKENIZER OUTPUT ==========\n")
two_sentences = [
    "I love learning about transformers.",
    "This error message is confusing."
]
encoded = tokenizer(two_sentences, padding=True, truncation=True, return_tensors="pt")
for i, s in enumerate(two_sentences):
    print("Sentence:", s)
    print("Tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"][i]))
    print("Input IDs:", encoded["input_ids"][i].tolist())
    print("Attention mask:", encoded["attention_mask"][i].tolist())
    print()

print("\n========== SENTIMENT PIPELINE ==========\n")
sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)
sentiment_sentences = [
    "I love this product.",
    "The service was terrible.",
    "The delivery was okay."
]
for s in sentiment_sentences:
    print(s, "->", sentiment(s))

print("\n========== NER PIPELINE ==========\n")
ner = pipeline("ner", aggregation_strategy="simple")
ner_sentences = [
    "Sundar Pichai works at Google in California.",
    "Apple opened a new office in Chennai.",
    "Narendra Modi visited Paris last week."
]
for s in ner_sentences:
    print(s, "->", [(e["word"], e["entity_group"]) for e in ner(s)])