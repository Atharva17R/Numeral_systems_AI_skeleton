from fastapi import FastAPI
from src.app.api import ocr, nlp, tutor
from src.app.api import ocr as ocrmod, nlp as nlpmod, tutor as tutormod
from fastapi import APIRouter
app = FastAPI(title='Numeral Systems AI')
app.include_router(ocr.router, prefix='/api/ocr')
app.include_router(nlp.router, prefix='/api/nlp')
app.include_router(tutor.router, prefix='/api/tutor')

@app.get('/')
async def root():
    return {'status':'ok', 'service':'Numeral Systems AI'}

from src.app.api import convert
app.include_router(convert.router, prefix="/api/convert")
