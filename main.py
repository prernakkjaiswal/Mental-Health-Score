import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
from fastapi.middleware.cors import CORSMiddleware

model = joblib.load('Mental_Health_score.pkl')

app = FastAPI()

app.add_middleware(CORSMiddleware,
    allow_origins=["*"],allow_methods=["*"],allow_headers=["*"],)

top_countries=['Other','India','USA','Canada','Australia','UK','Germany','Mexico','Turkey',
'France']
#a 1st pydantic modal
class Student(BaseModel):
    Age:int = Field(..., ge=10, le=100)
    Gender:Literal['Male', 'Female', 'Other']
    Country:str
    Academic_Level:Literal['High School', 'Undergraduate', 'Graduate', 'Postgraduate', 'Other']
    Most_Used_Platform:Literal['Facebook', 'LinkedIn', 'Instagram', 'Twitter', 'Snapchat', 'TikTok', 'YouTube', 'LINE', 'WeChat','KakaoTalk', 'VKontakte',  'Other']
    Purpose_Of_Use:Literal['Networking', 'Entertainment', 'Education', 'News']
    Avg_Daily_Usage_Hours:float= Field(..., ge=0, le=24)
    Daily_Unlocks:int = Field(..., ge=0)
    Study_Hours:float= Field(..., ge=0, le=24)
    Physical_Activity_Hours:float = Field(..., ge=0, le=24)
    Sleep_Hours_Per_Night:float = Field(..., ge=0, le=24)
    Stress_Level:Literal['Low', 'Medium', 'High', 'Very High']

#describe what we send back

class PredictionResponse(BaseModel):
    predicated_mental_health_score: float



@app.get("/")
def greet():

    return {"message": "Welcome to the Mental Health Score Prediction API!"}



@app.post("/predict",response_model=PredictionResponse)
def predict(data:Student):
    country_group =data.Country if data.Country in top_countries else 'Other'
    input_rows =pd.DataFrame([{'Age': data.Age,
                           'Gender': data.Gender,
                           'Country': data.Country,
                           'Academic_Level': data.Academic_Level,
                           'Most_Used_Platform': data.Most_Used_Platform,
                           'Purpose_Of_Use': data.Purpose_Of_Use,
                           'Avg_Daily_Usage_Hours': data.Avg_Daily_Usage_Hours,
                           'Daily_Unlocks': data.Daily_Unlocks,
                           'Study_Hours': data.Study_Hours,
                           'Physical_Activity_Hours': data.Physical_Activity_Hours,
                           'Sleep_Hours_Per_Night': data.Sleep_Hours_Per_Night,
                           'Stress_Level': data.Stress_Level,
                           'Grouped_country': country_group}])
    prediction = model.predict(input_rows)[0]
    return PredictionResponse(predicated_mental_health_score=round(float(prediction), 2))

import os
import uvicorn
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 2200))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
