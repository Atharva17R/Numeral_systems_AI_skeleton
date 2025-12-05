# Numeral Systems AI – Interactive Learning Backend  
**Author:** Atharva Rekhe  
**Enrollment Number:** 22113033  

---

## 📘 Project Overview
This project implements an **Interactive Learning Backend** using **FastAPI**, designed to help students understand and practice numeral systems such as Roman, Binary, and Mayan numerals.  

The backend provides:

### 🔢 Numeral Conversion  
Convert numbers across numeral systems (e.g., Decimal ↔ Roman, Decimal ↔ Mayan).

### 🧠 NLP-Based Student Answer Evaluation  
A custom-trained **T5-small** model + deterministic fallback system evaluates student explanations and returns:
- `correct: true/false`  
- Detailed, meaningful feedback  
- Raw model output  

### 🎮 Puzzle / Exercise Generator  
Generates math/numeral puzzles for learning.

### 🔍 OCR Recognition (if applicable)  
Extract numerals from images.

---

## 📁 Project Structure
numeral_systems_ai_skeleton/
│
├── src/
│ ├── app/
│ │ ├── api/
│ │ │ ├── convert.py # Numeral conversion API
│ │ │ ├── nlp.py # NLP evaluation API
│ │ │ ├── tutor.py # Puzzle generation API
│ │ │ └── ocr.py # OCR API (if implemented)
│ │ └── main.py # FastAPI app entry point
│ │
│ ├── nlp/
│ │ ├── finetune.py # T5 model fine-tuning script
│ │ ├── infer.py # Improved inference with fallback
│ │ └── data/ # Training/validation examples
│ │
│ └── utils/ # Helper functions
│
├── tests/
│ └── test_reasoner.py # Unit tests for NLP evaluator
│
├── requirements.txt
├── README.md
└── .gitignore

---

## 🚀 How to Run the Backend

### 1️⃣ Create Virtual Environment
```bash
python -m venv .venv

### 2️⃣ Activate Environment (Windows)
.venv\Scripts\activate

### 3️⃣ Install Dependencies
pip install -r requirements.txt

### 4️⃣ Download / Place Model Files

The fine-tuned NLP model is not in GitHub due to size constraints.
Place the model directory here:

models/nlp_t5/


(A Google Drive link will be provided separately.)

#### 5️⃣ Start the Server
uvicorn src.app.main:app --reload --port 8000

### 6️⃣ Open Swagger UI

Visit:
👉 http://127.0.0.1:8000/docs
Use it to test all API endpoints.

### Example requests:
   - Convert Arabic to Roman/Mayan:
     ```bash
     curl -X POST "http://localhost:8000/api/convert" -H "Content-Type: application/json" -d '{"number":47,"system":"mayan"}'
     ```

   - Evaluate student explanation (NLP):
     ```bash
     curl -X POST "http://localhost:8000/api/nlp/evaluate" -H "Content-Type: application/json" -d '{"student_answer":"two 20s + seven","reference":"47 in mayan is two 20s and seven dots"}'
     ```

# 🧠 NLP Evaluation Logic

src/nlp/infer.py uses a three-level evaluation system:

### 1. Model Output Parsing

Tries to read:
label: 0/1 ||| feedback: <text>

### 2. Deterministic Numeric Reasoning

If the model output is unclear:

Parses expressions like
"two 20s and seven dots" → 47
"I split 47 into 2 twenties and 7" → 47

If student value == reference value ⇒ correct.

### 3. Similarity-Based Fallback

If numeric parsing fails:
Uses text similarity to determine correctness.
This ensures reliable and consistent evaluation, suitable for student-learning systems.

# 🧪 Running Unit Tests

Run:python tests/test_reasoner.py
Example_output:
PASS: True
PASS: True
PASS: True

# 🔧 Technologies Used

Python 3.12
FastAPI
HuggingFace Transformers
PyTorch
Datasets
Uvicorn
Accelerate

# 📦 Submission Package Includes

✔ Source Code
✔ NLP Training + Inference
✔ Tests
✔ Requirements
✔ Swagger working screenshot
✔ README (this file)


