from pydantic import BaseModel, Field
from typing import List, Optional

class PatientProfile(BaseModel):
    patient_id: str
    name: str
    age: int
    chronic_conditions: List[str] 
    current_medications: List[str]
    recent_vitals: str 

class QueryRequest(BaseModel):
    patient_profile: PatientProfile
    query: str 

class CarePlan(BaseModel):
    diagnosis_reasoning: str
    immediate_action: str
    long_term_adjustment: str
    confidence_score: float
    citations: List[str]
    severity_level: str = "moderate"