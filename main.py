import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Iris Flower Predictor")

model = joblib.load("iris_model.joblib")
flower_names = ["setosa", "versicolor", "virginica"]


class Flower(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def home():
    return {"message": "Iris model API চলছে! /docs এ গিয়ে test করো"}


@app.post("/predict")
def predict(flower: Flower):
    features = [[
        flower.sepal_length,
        flower.sepal_width,
        flower.petal_length,
        flower.petal_width,
    ]]
    result = model.predict(features)[0]
    return {"prediction": flower_names[result]}


from transformers import pipeline

sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)


class TextInput(BaseModel):
    text: str


@app.post("/sentiment")
def sentiment(data: TextInput):
    result = sentiment_model(data.text)[0]
    return {"label": result["label"], "score": round(result["score"], 3)}
