import os
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent
TMP = BASE / "tmp_predict_test"

if TMP.exists():
    shutil.rmtree(TMP)
TMP.mkdir()

# Create a minimal predict.py that prints expected lines
predict_py = TMP / "predict.py"
predict_py.write_text('''print("==============================")
print("RECOMMENDATION RESULT")
print("==============================")
print("Customer ID : 12345")
print("Week Number : 47")
print("Recommended Offer Pool ID: 3")
print("==============================")
''')

# Import and run model_invoker
import sys
sys.path.insert(0, str(BASE))
from model_invoker import invoke_predict

res = invoke_predict("12345", 47, cwd=str(TMP))
print("invoke_predict returned:", res)
