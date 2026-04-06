from pydantic import BaseModel
from typing import List

class PredictionInput(BaseModel):
    features: List[float]

class PredictionLog(BaseModel):
    input_data: List[float]
    prediction: int
    model_name: str
