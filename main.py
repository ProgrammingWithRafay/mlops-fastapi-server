from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path(__file__).parent / "model.joblib"
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="Iris Classifier API", lifespan=lifespan)


@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: IrisFeatures):
    input_data = np.array(
        [
            [
                features.sepal_length,
                features.sepal_width,
                features.petal_length,
                features.petal_width,
            ]
        ]
    )
    prediction = int(app.state.model.predict(input_data)[0])
    return {
        "prediction": prediction,
        "class_name": CLASS_NAMES[prediction],
    }
