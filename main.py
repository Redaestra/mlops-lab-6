from fastapi import FastAPI, Depends
from pydantic import BaseModel
import joblib
import pandas as pd
import logging
import uvicorn
import os
from sqlalchemy import create_engine, Column, Integer, Float, String
from sqlalchemy.orm import declarative_base, sessionmaker, Session

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@db:5432/mlops_db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionRecord(Base):
    __tablename__ = "wine_predictions"
    id = Column(Integer, primary_key=True, index=True)
    alcohol = Column(Float)
    predicted_quality = Column(String)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

try:
    model = joblib.load("wine_model.joblib")
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")

app = FastAPI(title="Wine Quality Prediction API")

class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

@app.post("/predict", summary="Predict wine quality")
async def predict(wine: WineFeatures, db: Session = Depends(get_db)):
    try:
        total_acidity = wine.fixed_acidity + wine.volatile_acidity
        
        input_data = pd.DataFrame([{
            'total_acidity': total_acidity,
            'citric acid': wine.citric_acid,
            'residual sugar': wine.residual_sugar,
            'chlorides': wine.chlorides,
            'free sulfur dioxide': wine.free_sulfur_dioxide,
            'total sulfur dioxide': wine.total_sulfur_dioxide,
            'density': wine.density,
            'pH': wine.pH,
            'sulphates': wine.sulphates,
            'alcohol': wine.alcohol
        }])
        
        predict_val = model.predict(input_data)[0]
        quality_str = "Good Wine" if predict_val == 1 else "Average Wine"
        
        db_record = PredictionRecord(
            alcohol=wine.alcohol,
            predicted_quality=quality_str
        )
        db.add(db_record)
        db.commit()
        
        return {"prediction": quality_str}
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8005)