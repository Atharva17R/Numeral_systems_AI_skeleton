from fastapi import APIRouter
from pydantic import BaseModel
from src.app.utils.commons import convert_number

router = APIRouter()

class ConvertRequest(BaseModel):
    number: int
    system: str

@router.post("/")
async def convert(req: ConvertRequest):
    result, steps = convert_number(req.number, req.system)
    return {
        "input_number": req.number,
        "target_system": req.system,
        "converted_value": result,
        "steps": steps
    }
