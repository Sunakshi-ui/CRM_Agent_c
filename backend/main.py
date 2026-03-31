# main.py
from fastapi import FastAPI
from pydantic import BaseModel
import os

app = FastAPI()

class Ticket(BaseModel):
    remarks: str

@app.post("/classify")
def classify(ticket: Ticket):
    result = agent_chain.invoke({"input": ticket.remarks})
    return {"classification": result.tool_calls[0]["args"] if result.tool_calls else "General"}

@app.get("/dashboard")
def dashboard():
    recent = query_tickets(limit=20)
    return {"recent_tickets": recent}

# Run: uvicorn main:app --reload
# Test: curl -X POST "http://localhost:8000/classify" -d '{"remarks": "Payment failed"}'
