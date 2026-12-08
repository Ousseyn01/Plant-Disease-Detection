"""API FastAPI de prédiction.

Lancement (depuis la racine du projet) :
    uvicorn api.main:app --reload --port 8000

Documentation interactive : http://localhost:8000/docs
"""
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.predictor import load_model, predict, read_image  # noqa: E402

app = FastAPI(title="Potato Disease Detection API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://localhost:3000", "http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = load_model()


@app.get("/ping")
async def ping():
    return {"status": "ok"}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    try:
        image = read_image(data)
    except Exception:
        raise HTTPException(status_code=400, detail="Le fichier envoyé n'est pas une image valide.")
    return predict(MODEL, image)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8000)
