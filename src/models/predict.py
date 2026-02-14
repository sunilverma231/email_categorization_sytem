import torch
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F

def predict(text, config):
    tokenizer = BertTokenizer.from_pretrained(config["model_name"])

    model = BertForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=config["num_labels"]
    )
    model.load_state_dict(torch.load("model.pt"))
    model.eval()

    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**enc)
        probs = F.softmax(outputs.logits, dim=1)

    confidence, label = torch.max(probs, dim=1)
    return label.item(), confidence.item()
