# agent.py - Customer Support Classifier
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

from dotenv import load_dotenv

load_dotenv()
llm = ChatGroq(model="llama3.1-8b-instant")
 
@tool
def classify_ticket(remarks: str) -> dict:
    """Classify support ticket: billing/technical/account/general."""
    categories = {
        "billing": ["payment", "refund", "charge", "invoice", "billing"],
        "technical": ["login", "app", "crash", "loading", "error"],
        "account": ["password", "profile", "verify", "account"]
    }
    
    text = remarks.lower()
    for cat, keywords in categories.items():
        if any(kw in text for kw in keywords):
            return {
                "category": cat,
                "priority": "HIGH" if "urgent" in text else "MEDIUM",
                "recommended_agent": f"{cat}_team"
            }
    return {"category": "general", "priority": "LOW", "recommended_agent": "support"}

@tool  
def query_tickets(category: str = None, limit: int = 10) -> list:
    """Query recent tickets from Supabase."""
        
    # query = supabase.table("support_tickets").select("*").order("created_at", desc=True).limit(limit)
    # if category:
    #     query = query.eq("issue_category", category)
    # data = query.execute().data
    # return [{"ticket_id": t["ticket_id"], "remarks": t["remarks"], "category": t["issue_category"]} 
    #         for t in data]

# Agent chain
prompt = ChatPromptTemplate.from_template(
    "You are CRM support agent. Classify ticket and suggest action: {input}"
)
agent_chain = prompt | llm.bind_tools([classify_ticket, query_tickets])

# Test 
result = agent_chain.invoke({"input": "My payment failed for order #12345! Urgent!"})
print(result)
