"""
HealLink AI Service
--------------------
Microservice Python (FastAPI + ONNX Runtime) yang dipanggil oleh backend Go
lewat HTTP. Menyediakan dua endpoint utama sesuai proposal:

  POST /triage        -> Caregiver-Aware Triage
  POST /ner-summary    -> Voice Medical Summary (ekstraksi entitas medis)

Jalankan lokal:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Dari Go, panggil misalnya:
  http.Post("http://localhost:8000/triage", "application/json", body)
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI

from schemas import TriageRequest, TriageResponse, NERRequest, NERResponse
from inference.triage import run_triage, load_triage_model
from inference.ner import run_ner
from inference.clinical_ner import load_clinical_ner_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_triage_model()          # otak sosial (fine-tuned sendiri, ONNX)
    load_clinical_ner_model()    # otak klinis (model publik mfaruqi)
    yield


app = FastAPI(title="HealLink AI Service", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/triage", response_model=TriageResponse)
def triage(req: TriageRequest):
    return run_triage(req)


@app.post("/ner-summary", response_model=NERResponse)
def ner_summary(req: NERRequest):
    return run_ner(req)
