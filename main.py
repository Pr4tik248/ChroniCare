from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from models import QueryRequest, CarePlan, PatientProfile
from brain import ReflexionAgent
import os

app = FastAPI(title="ChronicCare AI (Gemini Edition)", description="ToT + RAG + Reflexion Engine")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = ReflexionAgent()

# Pre-load knowledge
startup_knowledge = [
    "Diabetic patients reporting dizziness with blood sugar > 180mg/dL requires hydration and ketone checks.",
    "Hypertension patients taking ACE inhibitors (like Lisinopril) should avoid excessive potassium.",
    "Beta-blockers can mask symptoms of hypoglycemia in diabetic patients."
]
agent.memory.ingest_guidelines(startup_knowledge)

@app.get("/")
async def root():
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    return FileResponse(html_path)

@app.post("/consult", response_model=CarePlan)
async def consult_agent(request: QueryRequest):
    try:
        result_text = agent.solve(request.patient_profile, request.query)
        return CarePlan(
            diagnosis_reasoning="Processed via Gemini Tree of Thought",
            immediate_action=result_text, 
            long_term_adjustment="Monitor vitals daily via RPM",
            confidence_score=0.98,
            severity_level="moderate",
            citations=["ChronicCare Medical DB", f"Patient ID: {request.patient_profile.patient_id}", f"Conditions: {', '.join(request.patient_profile.chronic_conditions)}", f"Medications: {', '.join(request.patient_profile.current_medications)}", f"Recent Vitals: {request.patient_profile.recent_vitals}"]
        )
    except Exception as e:
        print(f"Error in consult: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)