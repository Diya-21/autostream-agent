import os
import uuid
import logging
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage
from src.agent import agent_graph
from src.memory import get_initial_state

# Load env variables
load_dotenv()

app = FastAPI(title="AutoStream Social-to-Lead Agent API")

# Setup serving static files for the frontend
app.mount("/public", StaticFiles(directory="public"), name="public")

# In-memory dictionary to store session states
# Note: For production, this should be a DB or Redis
sessions = {}

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    session_id: str
    intent: str
    lead_captured: bool
    collected_fields: dict

@app.get("/")
def read_root():
    return FileResponse("public/index.html")

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    try:
        # Generate or retrieve session
        session_id = req.session_id
        if not session_id or session_id not in sessions:
            session_id = str(uuid.uuid4())
            sessions[session_id] = get_initial_state()
            logging.info(f"Created new session: {session_id}")

        state = sessions[session_id]
        
        # Add user message
        state["messages"].append(HumanMessage(content=req.message))

        # Run the workflow
        config = {"configurable": {"thread_id": session_id}}
        result_state = agent_graph.invoke(state, config)

        # Update stored state
        sessions[session_id] = result_state

        # Extract latest AI message
        ai_response = "I'm sorry, I couldn't process that."
        for msg in reversed(result_state["messages"]):
            if msg.type == "ai" and msg.content:
                ai_response = msg.content
                break

        # Check collected fields
        collected_fields = {
            "name": result_state.get("lead_name"),
            "email": result_state.get("lead_email"),
            "platform": result_state.get("lead_platform"),
        }

        return ChatResponse(
            response=ai_response,
            session_id=session_id,
            intent=result_state.get("current_intent", "unknown"),
            lead_captured=result_state.get("lead_captured", False),
            collected_fields=collected_fields
        )

    except Exception as e:
        logging.error(f"Error in chat endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
