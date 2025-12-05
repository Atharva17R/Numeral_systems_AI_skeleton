# src/nlp/infer.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch, re, os, threading, time
from difflib import SequenceMatcher

MODEL_DIR = "models/nlp_t5"

# small word->number mapping for common words used in student answers
_WORDS_TO_NUM = {
    "zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,
    "ten":10,"eleven":11,"twelve":12,"thirteen":13,"fourteen":14,"fifteen":15,"sixteen":16,"seventeen":17,"eighteen":18,"nineteen":19,
    "twenty":20,"thirty":30,"forty":40,"fifty":50,"sixty":60,"seventy":70,"eighty":80,"ninety":90
}

def word_to_num(word):
    word = word.lower().strip()
    if word.isdigit():
        return int(word)
    if word in _WORDS_TO_NUM:
        return _WORDS_TO_NUM[word]
    # handle hyphen like 'twenty-one'
    if "-" in word:
        parts = word.split("-")
        total = 0
        for p in parts:
            if p in _WORDS_TO_NUM:
                total += _WORDS_TO_NUM[p]
            else:
                try:
                    total += int(p)
                except:
                    return None
        return total
    return None

def extract_first_integer(text):
    m = re.search(r"\b(\d+)\b", text)
    if m:
        return int(m.group(1))
    return None

def parse_twenties_expression(text):
    """
    Parse expressions such as:
    - "two 20s and seven dots"
    - "2 twenties + 7"
    - "20+20+7"
    - "2 twenties and 7 ones"
    Returns integer value or None.
    """
    txt = text.lower()
    # try explicit sum like "20+20+7" or "20 + 20 + 7"
    if re.search(r"\d+\s*[\+\-]\s*\d+", txt):
        try:
            # keep only digits, +, -, spaces
            cleaned = re.sub(r"[^0-9\+\-\s]", "", txt)
            return eval(cleaned)  # safe-ish because cleaned only digits and +/- and spaces
        except Exception:
            pass

    # pattern: "<N> twenties (and|,) <M> (ones|dots|dots)"
    m = re.search(r"(\w+)\s*(?:twenties|20s|20's|twenty)s?\s*(?:and|,|\+)\s*(\w+)", txt)
    if m:
        a, b = m.group(1), m.group(2)
        a_n = word_to_num(a)
        b_n = word_to_num(b)
        if a_n is not None:
            if b_n is None:
                # maybe the second is like "seven dots" where 'seven' is first token
                b_word = re.match(r"(\w+)", b)
                if b_word:
                    b_n = word_to_num(b_word.group(1))
            if b_n is not None:
                return a_n * 20 + b_n

    # pattern: "<N> 20s and <M>" like "2 20s and 7"
    m = re.search(r"(\d+)\s*20s?\s*(?:and|,|\+)\s*(\d+)", txt)
    if m:
        return int(m.group(1)) * 20 + int(m.group(2))

    # pattern: "two 20s and seven dots" more flexible
    m = re.search(r"(\w+)\s*20s?\s*(?:and|,|\+)\s*(\w+)", txt)
    if m:
        a = word_to_num(m.group(1))
        b = word_to_num(m.group(2))
        if a is not None and b is not None:
            return a * 20 + b

    # pattern: "<N> twenties" alone (e.g., "two twenties" -> 40)
    m = re.search(r"(\w+)\s*(?:twenties|20s?)", txt)
    if m:
        a = word_to_num(m.group(1))
        if a is not None:
            return a * 20

    return None

def similarity(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

class Reasoner:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # lazy load at creation to preserve previous behavior
        print(">>> Loading tokenizer & model (may take a moment)...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir)
        self.model.to(self.device)
        print(">>> Model ready.")

    def evaluate(self, student, reference):
        """
        Attempt model inference; if output cannot be parsed or looks like repetition,
        use deterministic numeric checks (preferred) before falling back to string similarity.
        """

        # 1) Model attempt (non-fatal)
        decoded = ""
        try:
            prompt = f"evaluate: student: {student} ||| reference: {reference}"
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
            outputs = self.model.generate(**inputs, max_length=128, num_beams=3, early_stopping=True)
            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        except Exception:
            decoded = ""

        # 2) Try to parse model output for explicit label/feedback
        label = None
        feedback = None
        m_label = re.search(r"label\s*:\s*([01])", decoded, flags=re.IGNORECASE)
        if m_label:
            try:
                label = int(m_label.group(1))
            except:
                label = None

        if "feedback" in decoded.lower():
            try:
                feedback = decoded.split("feedback:",1)[1].strip()
            except:
                feedback = decoded.strip()

        if label is not None and feedback:
            return {"correct": bool(label == 1), "feedback": feedback, "raw_output": decoded}

        # 3) Deterministic numeric fallback:
        # extract numeric value from reference (look for explicit integer)
        ref_num = extract_first_integer(reference)
        if ref_num is None:
            # maybe reference says "two 20s..." etc, try parse
            ref_num = parse_twenties_expression(reference)

        # from student, try to parse similarly
        stud_num = extract_first_integer(student)
        if stud_num is None:
            stud_num = parse_twenties_expression(student)

        # also try parse digits/words inside decoded (model echo) if student didn't give numbers
        if stud_num is None and decoded:
            stud_num = extract_first_integer(decoded)
            if stud_num is None:
                stud_num = parse_twenties_expression(decoded)

        # If both numeric values found, compare
        if ref_num is not None and stud_num is not None:
            if ref_num == stud_num:
                return {"correct": True, "feedback": f"Numeric check: both equal to {ref_num}.", "raw_output": decoded}
            else:
                return {"correct": False, "feedback": f"Numeric check: student={stud_num} vs reference={ref_num}.", "raw_output": decoded}

        # 4) If numeric checks failed, try similarity between student and reference
        sim = similarity(student, reference)
        if sim > 0.70:
            return {"correct": True, "feedback": "Matches the reference (text similarity).", "raw_output": decoded}
        else:
            # as last-resort, return model raw output if any, else deterministic false
            if decoded:
                # if decoded repeats the reference many times, treat as repetition and use similarity of student/ref
                repeated_ref = reference.lower() in decoded.lower() and len(decoded) > len(reference) * 1.5
                if repeated_ref and sim > 0.6:
                    return {"correct": True, "feedback": "Matches the reference (detected repetition but student text similar).", "raw_output": decoded}
                # otherwise return the model output but flag as false if low sim
                return {"correct": False, "feedback": decoded, "raw_output": decoded}
            else:
                return {"correct": False, "feedback": "Does not match the reference.", "raw_output": decoded}

# singleton for API
try:
    reasoner = Reasoner(MODEL_DIR)
except Exception as e:
    print("Warning: reasoner init failed:", e)
    reasoner = None
