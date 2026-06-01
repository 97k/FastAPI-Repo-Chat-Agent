from mcp.server.fastmcp import FastMCP
import uvicorn
from loguru import logger
import json
from src.shared.logger_setup import configure_logging
from src.orchestrator.master_orchestrator import build_master_orchestrator
from burr.core.state import State

mcp = FastMCP("orchestrator")
configure_logging("orchestrator")

@mcp.tool()
async def analyze_query(query: str, history: str = "[]") -> str:
    """
    Exposes the Master Orchestrator's planning capability.
    Generates an ExecutionPlan (DAG) from a user query without actually running the execution step.
    """
    logger.info("Analyzing query via MCP")
    app = build_master_orchestrator().with_state(
        messages=json.loads(history) + [{"role": "user", "content": query}]
    ).build()
    
    # We halt after planner_step so it just analyzes and plans.
    last_action, result_state, _ = await app.arun(halt_after=["planner_step"])
    
    plan = result_state.get("execution_plan")
    if plan:
        return json.dumps(plan, indent=2)
    return "Could not generate execution plan or requested clarification."

@mcp.tool()
async def synthesize_response(query: str, task_results: str) -> str:
    """
    Exposes the Master Orchestrator's synthesis capability.
    Provide the user query and a JSON string of task results, and it returns the synthesized final answer.
    """
    logger.info("Synthesizing response via MCP")
    try:
        results = json.loads(task_results)
    except Exception:
        return "Error: task_results must be valid JSON."
        
    app = build_master_orchestrator().with_state(
        messages=[{"role": "user", "content": query}],
        task_results=results
    ).build()
    
    # Force start at synthesize_step
    _, result_state, _ = await app.arun(
        halt_after=["synthesize_step"],
        force_start_action="synthesize_step"
    )
    
    return result_state.get("response", "Synthesis failed.")

app = mcp.sse_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8004)
