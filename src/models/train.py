import pandas as pd
import os
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.preprocessing import LabelEncoder


def train_model(csv_path="data/emails.csv", config=None):

    # Load data
    df = pd.read_csv(csv_path)

    # Combine subject and text columns for email content
    df["text"] = df["subject"] + " " + df["text"]

    # Encode labels
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["category"])

    # Convert to HuggingFace dataset
    dataset = Dataset.from_pandas(df[["text", "label"]])

    # Use config values if provided, else defaults
    model_name = config["model_name"] if config and "model_name" in config else "microsoft/MiniLM-L12-H384-uncased"
    epochs = config["epochs"] if config and "epochs" in config else 1
    batch_size = config["batch_size"] if config and "batch_size" in config else 8
    max_length = config["max_length"] if config and "max_length" in config else 128

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

    dataset = dataset.map(tokenize, batched=True)

    # Split train/test
    dataset = dataset.train_test_split(test_size=0.1)

    # Load model with dynamic num_labels
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(le.classes_)
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir="saved_model",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        logging_steps=50,
        save_strategy="epoch",
        load_best_model_at_end=False,
        report_to="none"                 # disables wandb
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"]
    )

    # Train
    trainer.train()

    # Save model + tokenizer + label encoder
    os.makedirs("saved_model", exist_ok=True)
    trainer.save_model("saved_model")
    tokenizer.save_pretrained("saved_model")
    torch.save(le, "saved_model/label_encoder.pt")

    print("✅ MiniLM model trained & saved successfully!")


if __name__ == "__main__":
    train_model()
