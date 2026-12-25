# Iris Flower API 🌸

A machine learning model served as a REST API with FastAPI. Send flower
measurements, get back the predicted iris species: `setosa`, `versicolor`,
or `virginica`. A second endpoint serves a pretrained Hugging Face
sentiment model: send English text, get back `POSITIVE` or `NEGATIVE`.

Built by Anjan Halder while learning AI engineering in Bengali — this is
project 5 of his journey, and his first model served through an API.

## How it works

1. `train_model.py` trains a scikit-learn pipeline
   (`StandardScaler` + `LogisticRegression`) on the Iris dataset
   (105 train / 45 test flowers, stratified split) and saves it to
   `iris_model.joblib`. Test accuracy: **0.911**.
2. `main.py` is a FastAPI app that loads the saved model once at startup
   and answers prediction requests. Input is validated with a Pydantic
   model, so wrong data gets a clear 422 error instead of a crash.
3. `POST /sentiment` uses a pretrained DistilBERT model from Hugging Face
   (`distilbert-base-uncased-finetuned-sst-2-english`) through the
   `transformers` pipeline — no training needed, the model downloads on
   first run. `sentiment_test.py` tries the same model from the terminal.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs and try `POST /predict`, or:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

Response:

```json
{"prediction": "setosa"}
```

Sentiment:

```bash
curl -X POST http://127.0.0.1:8000/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "The biryani was amazing!"}'
```

Response:

```json
{"label": "POSITIVE", "score": 1}
```

> Note: if port 8000 is already used by another server on your machine,
> add `--port 8001` and open http://127.0.0.1:8001/docs instead.

## Run with Docker / Podman

```bash
podman build -t iris-flower-api .
podman run --rm -p 8001:8000 iris-flower-api
```

Then open http://127.0.0.1:8001/docs. The model trains during the image
build; the sentiment model downloads on first container start. The same
commands work with `docker` instead of `podman`.

## Concepts practiced

- Train/test split with `stratify`
- Feature scaling inside a `Pipeline` (no data leakage)
- Saving and loading a trained model with `joblib`
- Serving a model with FastAPI (`GET /`, `POST /predict`)
- Using a pretrained Hugging Face model with `transformers` pipeline (`POST /sentiment`)
- Request validation with Pydantic `BaseModel`
- Interactive API docs at `/docs`
- Packaging the API in a container with a `Dockerfile` (built and run with Podman)

## Honest note

The model only knows the three iris species it was trained on. Give it a
rose and it will still answer one of the three — a model can only
recognize what it was taught. Teaching it new flowers means new labeled
data and retraining.
