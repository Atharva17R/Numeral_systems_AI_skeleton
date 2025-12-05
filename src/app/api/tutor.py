from fastapi import APIRouter
router = APIRouter()

@router.post('/generate')
async def generate_puzzle():
    # Simple few-shot placeholder; replace with LLM calls later
    puzzle = {
        'prompt': 'In a language, 1=., 5=- (bar). If \'..-\' means 7, what does \'--..\' mean?',
        'solution': '12 (two bars = 10, two dots = 2).'
    }
    return puzzle
