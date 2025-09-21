from fastapi import FastAPI
import uvicorn
import pandas as pd
import joblib
import json
from catboost import CatBoostClassifier

app = FastAPI()
model = joblib.load('final_model.joblib')

@app.get("/")
async def root(datapath: str):
    try:
        test_df = pd.read_csv(datapath)
        preds = model.predict(test_df)
        test_df['prediction'] = preds
        return test_df[['id','prediction']].to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run("main:app",reload=True, host='0.0.0.0')

