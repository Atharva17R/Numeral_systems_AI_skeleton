from fastapi import APIRouter
from pydantic import BaseModel
from src.nlp.infer import reasoner

router = APIRouter()

class EvalRequest(BaseModel):
    student_answer: str
    reference: str

@router.post("/evaluate")
async def evaluate(req: EvalRequest):
    res = reasoner.evaluate(req.student_answer, req.reference)
    return res
