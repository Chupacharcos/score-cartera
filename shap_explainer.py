import joblib
import shap
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List
from pathlib import Path
from risk import analyse_portfolio

router = APIRouter()
class AssetWeight(BaseModel):
    ticker: str
    weight: float
class PortfolioRequest(BaseModel):
    portfolio: List[AssetWeight]

@router.post("/explain")
def explain(req: PortfolioRequest):
    portfolio = [{"ticker": a.ticker, "weight": a.weight} for a in req.portfolio]
    if not portfolio:
        return {"error": "Portfolio vacío"}
    # Cargar el modelo HMM
    model_path = Path(__file__).resolve().parent / "artifacts/hmm_model.joblib"
    hmm_model = joblib.load(model_path)
    # Crear un explainer SHAP
    explainer = shap.Explainer(hmm_model)
    # Preparar los datos para el modelo
    # Aquí se asume que existe una función preprocess_data que prepara los datos para el modelo
    data = preprocess_data(portfolio)
    # Calcular las SHAP values
    shap_values = explainer(data)
    # Convertir los SHAP values a un formato legible
    shap_dict = shap_values.values.tolist()
    return {"shap_values": shap_dict}

def preprocess_data(portfolio):
    # Implementar la lógica de preprocesamiento de datos aquí
    pass
