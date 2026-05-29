from fastapi import FastAPI
from pydantic import BaseModel
from src.orchestrator.master_orchestrator import build_master_orchestrator
import uuid
from loguru import logger

app = FastAPI(title="FastAPI Repository Chat Agent")

class ChatRequest(BaseModel):
    message: str

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    logger.info(f"Received API request: {request.message}")
    app_id = str(uuid.uuid4())
    builder = build_master_orchestrator()
    burr_app = builder.with_state(
        messages=[{"role": "user", "content": request.message}],
        summarised_messages=[],
        execution_plan=None,
        clarification_question=None,
        task_results={},
        response="",
        status="init"
    ).build()
    
    # Run the state machine to completion or halting state
    last_action, result_state, _ = await burr_app.arun(halt_after=["synthesize_step"])
    
    if result_state.get("clarification_question"):
        return {"status": "clarification_needed", "message": result_state["clarification_question"]}
        
    return {
        "status": "success",
        "response": result_state.get("response", "No response generated"),
        "plan_executed": result_state.get("execution_plan")
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
