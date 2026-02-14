# Email Categorization System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Build](https://img.shields.io/badge/build-passing-brightgreen)]()

## Overview

The **Email Categorization System** is a machine learning project designed to automatically classify emails into predefined categories. Leveraging advanced NLP techniques and deep learning, this system helps streamline email management and improve productivity.

---


## Model Used

We use the **MiniLM (microsoft/MiniLM-L12-H384-uncased)** transformer model for sequence classification. This lightweight transformer provides a strong balance between speed and accuracy, making it suitable for production and CPU-based inference.

**Model configuration:**
- Model: `microsoft/MiniLM-L12-H384-uncased`
- Epochs: 2
- Batch size: 16
- Max sequence length: 128
- Confidence threshold: 0.70

---

## Tech Stack

- **Programming Language:** Python 3.8+
- **Deep Learning Framework:** PyTorch
- **NLP:** HuggingFace Transformers, Tokenizers
- **Data Processing:** Pandas, Numpy
- **API:** FastAPI
- **Configuration:** YAML
- **Logging:** Custom Python logger

---

## Project Structure

```
email_categorization_sytem/
├── data/                  # Raw and processed data
├── saved_model/           # Trained models and checkpoints
├── src/
│   ├── api/               # FastAPI app
│   ├── config/            # Configuration files
│   ├── data/              # Data loading and preprocessing
│   ├── features/          # Feature engineering (e.g., n-grams)
│   ├── models/            # Model training, prediction, and evaluation
│   └── utils/             # Utility functions (e.g., logging)
├── requirements.txt       # Python dependencies
├── pyproject.toml         # Project metadata
├── run_train.py           # Training script
└── README.md              # Project documentation
```

---

## Stages & Improvements

### 1. Data Collection & Preprocessing
- Collected and cleaned email data (`train_emails.csv`).
- Preprocessed text (tokenization, normalization) using custom scripts.

### 2. Feature Engineering
- Implemented n-gram features for better text representation.
- Explored additional features to improve model accuracy.

### 3. Model Development
- Built initial models using traditional ML algorithms.
- Transitioned to deep learning models (PyTorch, Transformers) for improved performance.
- Fine-tuned transformer models for email classification.

### 4. Training & Evaluation
- Trained models with various hyperparameters and architectures.
- Saved checkpoints for reproducibility and further tuning.
- Evaluated models using accuracy, precision, recall, and F1-score.

### 5. Model Optimization
- Switched to more advanced transformer architectures for better results.
- Applied label encoding and improved tokenization.
- Regularly monitored and logged training metrics.

### 6. API Development
- Developed a FastAPI-based REST API for model inference.
- Enabled easy integration with external systems.

### 7. Deployment & Usage
- Provided scripts and configuration for easy deployment.
- Documented usage instructions and API endpoints.

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the model:**
   ```bash
   python run_train.py
   ```
3. **Start the API server:**
   ```bash
   uvicorn src.api.app:app --reload
   ```

---

## API Endpoints

- `POST /predict` — Predict the category of an email.
- `GET /health` — Health check endpoint.

---

## Model Artifacts
- Trained models and checkpoints are stored in `saved_model/`.
- Includes config files, label encoders, and tokenizer artifacts.

---

## Contributing

Contributions are welcome! Please open issues or submit pull requests for improvements.

---

## License

This project is licensed under the MIT License.
