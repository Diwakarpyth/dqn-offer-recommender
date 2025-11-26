from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from typing import Optional
import sys
from model_invoker import invoke_predict

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="DQN Offer Recommender")


class RecommendRequest(BaseModel):
    cust_id: str
    week_nbr: Optional[int] = None


class RecommendResponse(BaseModel):
    cust_id: str
    offer_pool_id: int


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    try:
        result = invoke_predict(str(req.cust_id), req.week_nbr, cwd=str(BASE_DIR))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if not result:
        raise HTTPException(status_code=500, detail="Prediction failed or no output parsed.")

    return RecommendResponse(cust_id=result["cust_id"], offer_pool_id=result["offer_pool_id"])


@app.get("/recommend", response_model=RecommendResponse)
def recommend_get(cust_id: str, week_nbr: Optional[int] = None):
    """Quick GET endpoint for testing in a browser or via curl.

    Example: /recommend?cust_id=123&week_nbr=45
    """
    try:
        result = invoke_predict(str(cust_id), week_nbr, cwd=str(BASE_DIR))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if not result:
        raise HTTPException(status_code=500, detail="Prediction failed or no output parsed.")

    return RecommendResponse(cust_id=result["cust_id"], offer_pool_id=result["offer_pool_id"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
