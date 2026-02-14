import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_path = "saved_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

samples = [
"""Dear Marketing Team,
I am a content creator interested in collaborating with your brand on social media campaigns.
Could you please share details about partnership opportunities and promotion guidelines?
I believe this collaboration could help increase your online visibility.
Looking forward to your response."""
]

for text in samples:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        conf = torch.max(probs).item()

    print(f"\nText: {text}")
    print(f"Predicted Label: {pred}")
    print(f"Confidence: {conf:.2f}")
