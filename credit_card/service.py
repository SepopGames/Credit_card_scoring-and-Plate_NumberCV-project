import joblib
from fastapi import FastAPI
from pydantic import BaseModel


# ---------- ТВОЙ БЛОК (оставляем как есть) ----------
class ClientData(BaseModel):
    age: int
    income: float
    education: bool
    work: bool
    car: bool

app = FastAPI()

model = joblib.load("model.pkl")

@app.post("/credit_card")
def score(data: ClientData):
    if data.income < 20.0:
        return {"approved": False}
    features = [data.age, data.income, data.education, data.work, data.car]
    approved = not model.predict([features])[0].item()
    return {"approved": approved}
