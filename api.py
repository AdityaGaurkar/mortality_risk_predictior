from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from src.schemas import PredictRequest, PredictResponse
from src.predict import load_artifact, predict

# Lifespan: load the model once at startup, not on every request
artifact = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    artifact.update(load_artifact("models/artifact.pkl"))
    yield  # app runs here
    artifact.clear()

app = FastAPI(
    title="Mortality Risk API",
    description="5-year mortality risk from NHANES survival model",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bool(artifact)}

@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(request: PredictRequest):
    try:
        result = predict(artifact, request.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))