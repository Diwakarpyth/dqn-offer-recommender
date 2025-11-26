import subprocess
import sys
import re
from typing import Optional


RECOMMEND_PATTERN = re.compile(r"Recommended Offer Pool ID:\s*(\d+)")
CUSTOMER_PATTERN = re.compile(r"Customer ID\s*: \s*(\S+)")


def invoke_predict(cust_id: str, week_nbr: Optional[int], cwd: Optional[str] = None, timeout: int = 60):
    """
    Invoke the existing `predict.py` script as a subprocess and parse its output.

    Returns a dict {"cust_id": str, "offer_pool_id": int} on success.
    On failure raises RuntimeError including stdout/stderr to help debugging.
    """
    cmd = [sys.executable, "predict.py", "--cust_id", str(cust_id)]
    if week_nbr is not None:
        cmd += ["--week_nbr", str(int(week_nbr))]

    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"Prediction timed out after {timeout}s: {e}")

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    if proc.returncode != 0:
        raise RuntimeError(f"predict.py failed (rc={proc.returncode}).\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}")

    # Attempt to parse recommended offer id
    offer_match = RECOMMEND_PATTERN.search(stdout)
    cust_match = CUSTOMER_PATTERN.search(stdout)

    if not offer_match:
        # Try alternate pattern (some prints use different spacing)
        alt = re.search(r"Recommended Offer Pool ID[:\s]+(\d+)", stdout)
        if alt:
            offer_match = alt

    if not offer_match:
        raise RuntimeError(f"Could not parse recommended offer from predict.py output.\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}")

    offer_id = int(offer_match.group(1))
    cust = cust_id
    if cust_match:
        cust = cust_match.group(1)

    return {"cust_id": cust, "offer_pool_id": offer_id}
