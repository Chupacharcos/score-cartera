import joblib
from fastapi import APIRouter
from pathlib import Path

router = APIRouter()

@router.get('/performance')
def get_model_performance():
    metadata_path = Path(__file__).resolve().parent / 'artifacts/metadata.json'
    metadata = json.loads(metadata_path.read_text())
    return metadata