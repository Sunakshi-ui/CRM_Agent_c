import os
import pandas as pd
import joblib
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Load the comprehensive model pipeline globally
try:
    classifier = joblib.load('ticket_classifier.pkl')
except FileNotFoundError:
    raise FileNotFoundError("Run train.py first to generate your serialized ticket_classifier.pkl model file.")

llm = ChatGroq(model="llama3.1-8b-instant", temperature=0.1)

@tool
def classify_ticket(remarks: str, report_delay_days: int = 0, hour_reported: int = 12, customer_city: str = "Unknown") -> dict:
    """
    Classify a support ticket by sending textual parameters and tabular elements into the trained Logistic Regression pipeline.
    """
    # Cast incoming inputs to DataFrame format mapping exact pipeline signature
    payload = pd.DataFrame([{
        'customer_remarks': remarks.lower().strip(),
        'report_delay_days': int(report_delay_days),
        'hour_reported': int(hour_reported),
        'Customer_City': customer_city
    }])
    
    # Run Inference
    predicted_category = classifier.predict(payload)[0]
    prediction_probabilities = classifier.predict_proba(payload)[0]
    confidence_score = max(prediction_probabilities)
    
    return {
        "category": str(predicted_category),
        "confidence": f"{confidence_score:.2%}",
        "priority": "HIGH" if "urgent" in remarks.lower() or confidence_score < 0.35 else "MEDIUM",
        "routing_destination": f"{predicted_category}_escalation_tier"
    }

@tool
def query_tickets(category: str = None, limit: int = 10) -> str:
    """Query recent historical records matching a category filter."""
    return f"Mock query executed for category: {category} with limitation boundary: {limit}."

# Construct System Context Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an enterprise CRM AI Orchestrator running on top of a hybrid Machine Learning backbone.\n"
        "Your task is to parse customer inquiries, call tools with inferred parameters, and formulate analytical answers."
    )),
    ("human", "{input}")
])

agent_chain = prompt | llm.bind_tools([classify_ticket, query_tickets])

# Execution Test Run
result = agent_chain.invoke({"input": "My billing invoice is completely wrong for order #12345! This is highly urgent, fix it from Mumbai."})

print("🤖 LLM Tool Invocations:")
print(result.tool_calls)