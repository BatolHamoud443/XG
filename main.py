from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
import joblib
import re
import xgboost as xgb

# ===================== FastAPI init =====================
app = FastAPI(title="XGBoost ML API")

# ===================== Paths ============================
MODEL_PATH = "/root/XG/xgb_model"

# ===================== Load TF-IDF and Label Encoder ===
tfidf = joblib.load(f"{MODEL_PATH}/tfidf_vectorizer.joblib")
label_encoder = joblib.load(f"{MODEL_PATH}/label_encoder.joblib")
label_info = joblib.load(f"{MODEL_PATH}/label_info_dict.joblib")

# ===================== Load XGBoost Model ===============
xgb_model = xgb.Booster()
xgb_model.load_model(f"{MODEL_PATH}/xgb_model.json")

# ===================== Input data structure ============
class InputItem(BaseModel):
    id: str
    bydoc: str

class InputRequest(BaseModel):
    inputs: List[InputItem]

# ===================== Prediction endpoint ============
@app.post("/predict")
def predict_batch(input_data: InputRequest):
    try:
        texts = [item.bydoc for item in input_data.inputs]
        ids = [item.id for item in input_data.inputs]

        # Clean text
        texts_clean = [re.sub(r'[^a-zа-я0-9\s]', ' ', str(t).lower()) for t in texts]

        # Transform with TF-IDF
        X_tfidf = tfidf.transform(texts_clean)

        # XGBoost DMatrix
        dmatrix = xgb.DMatrix(X_tfidf)

        # Predict probabilities
        probs = xgb_model.predict(dmatrix)
        if len(probs.shape) == 1:  # binary case
            probs = np.vstack([1 - probs, probs]).T

        # Predicted class
        pred_ids = np.argmax(probs, axis=1)
        pred_labels = label_encoder.inverse_transform(pred_ids)
        
        # Get confidence scores
        confidences = np.max(probs, axis=1)

        # Build response - MATCHING ORIGINAL FORMAT
        results = []
        for obj_id, label, confidence in zip(ids, pred_labels, confidences):
            info = label_info.get(label, {})
            results.append({
                "id": obj_id,
                "vri_code_m": info.get("vri_code", ""),  # Changed from vri_code to vri_code_m
                "vri_name_m": label,                     # Changed from vri_name to vri_name_m
                "classid": info.get("classid", None),
                "confidence": float(confidence)           # Added confidence
            })

        return {"predictions": results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Optional: Add root endpoint
@app.get("/")
def read_root():
    return {"message": "XGBoost ML API is running!"}
