#Build API using FastAPI
from fastapi import FastAPI


from typing import Callable
from starlette.types import ASGIApp
import pickle
import pandas as pd

app = FastAPI()

model = pickle.load(open('titanic_model.pkl','rb'))

@app.get('/')
def home():
    return {"message":"Titanic Model API Running"}

@app.post('/predict')
def predict(data: dict):
    df = pd.DataFrame([data])
    prediction = model.predict(df)
    return {"prediction": int(prediction[0])}