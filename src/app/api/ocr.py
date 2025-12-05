from fastapi import APIRouter, UploadFile, File
from PIL import Image
import io
router = APIRouter()

@router.post('/predict')
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()
    # For now return a stub; replace with model inference later
    return {'system': 'stub', 'predicted_number': None, 'confidence': 0.0}
