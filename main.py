from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

model = None

@app.on_event("startup")
def load_model():
    global model
    model = joblib.load("wine_model.pkl")


class WineFeatures(BaseModel):
    alcohol: float
    malic_acid: float
    ash: float
    alcalinity_of_ash: float
    magnesium: float
    total_phenols: float
    flavanoids: float
    nonflavanoid_phenols: float
    proanthocyanins: float
    color_intensity: float
    hue: float
    od280_od315: float
    proline: float


@app.get("/")
def root():
    return {"message": "Wine Prediction API"}


@app.post("/predict")
def predict(features: WineFeatures):

    data = np.array([[
        features.alcohol,
        features.malic_acid,
        features.ash,
        features.alcalinity_of_ash,
        features.magnesium,
        features.total_phenols,
        features.flavanoids,
        features.nonflavanoid_phenols,
        features.proanthocyanins,
        features.color_intensity,
        features.hue,
        features.od280_od315,
        features.proline
    ]])

    prediction = model.predict(data)

    return {"prediction": int(prediction[0])}
