
!pip install transformers datasets

# Import libraries
from transformers import pipeline

# Load pretrained sentiment analysis model
classifier = pipeline("sentiment-analysis")


sentences = [
    "I love this product",
    "This movie was terrible",
    "The food was amazing",
    "I am very disappointed with the service"
]

results = classifier(sentences)

for text, result in zip(sentences, results):
    print("Sentence:", text)
    print("Sentiment:", result['label'])
    print("Confidence:", result['score'])
    print()