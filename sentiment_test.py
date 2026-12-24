from transformers import pipeline

classifier = pipeline("sentiment-analysis")

texts = [
    "The biryani was amazing!",
    "The service was very slow and rude.",
    "I love learning AI every day.",
    "The biryani was amazing, but the service was slow.",
]

for text in texts:
    result = classifier(text)[0]
    print(text, "->", result["label"], round(result["score"], 3))
