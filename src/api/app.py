
from fastapi import FastAPI
from pydantic import BaseModel
from src.models.predict import predict
import yaml


app = FastAPI()
config = yaml.safe_load(open("src/config/config.yaml"))

class PredictRequest(BaseModel):
    text: str


@app.post("/predict")
def classify_email(request: PredictRequest):
    label, conf = predict(request.text, config)
    if conf < config["confidence_threshold"]:
        return {"bucket": "NEW_CATEGORY", "confidence": conf}
    return {"bucket": int(label), "confidence": conf}
