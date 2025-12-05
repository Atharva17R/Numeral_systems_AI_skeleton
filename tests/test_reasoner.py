# tests/test_reasoner.py
import sys
import os

# Add project root to sys.path so "src" package can be imported.
# This makes the test runnable from any CWD when executing the file directly.
ROOT = os.path.dirname(os.path.dirname(__file__))  # repo root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.nlp.infer import reasoner

pairs = [
    ("two 20s and seven dots", "47 in mayan is two 20s and seven dots", True),
    ("4 tens and 7 ones", "47 in mayan is two 20s and seven dots", False),
    ("I split 47 into 2 twenties and 7", "47 in mayan is two 20s and seven dots", True),
]

for student, reference, expected in pairs:
    res = reasoner.evaluate(student, reference)
    ok = res["correct"] == expected
    print(f"STUDENT: {student!r}\nREF:     {reference!r}\nRESULT:  {res}\nPASS:    {ok}\n{'-'*40}")
