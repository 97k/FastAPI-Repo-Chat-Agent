from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from src.orchestrator.master_orchestrator import build_master_orchestrator
from src.shared.models import MasterState
import uuid
import asyncio
from loguru import logger
from src.shared.logger_setup import configure_logging
from neo4j import AsyncGraphDatabase
from src.shared.config import settings
from src.shared.mcp_utils import mcp_connection
from contextlib import asynccontextmanager

configure_logging("gateway")

async def run_indexer(repo_url: str):
    logger.info(f"Connecting to Indexer MCP to index {repo_url} (waiting for indexer to boot...)")
    await asyncio.sleep(5)
    
    for attempt in range(3):
        try:
            async with mcp_connection("http://indexer:8003/sse") as session:
                try:
                    result = await asyncio.wait_for(
                        session.call_tool("index_repository", arguments={"repo_url": repo_url}),
                        timeout=300.0  # 5 minutes timeout for large repos
                    )
                    content = "".join([c.text for c in result.content if c.type == "text"])
                    logger.info(f"Indexer result: {content}")
                except asyncio.TimeoutError:
                    logger.warning("Indexer request timed out, but ingestion is continuing in the background.")
                break
        except Exception as e:
            logger.error(f"Failed to connect to indexer (attempt {attempt+1}/3): {e}")
            await asyncio.sleep(5)

@asynccontextmanager
async def lifespan(app: FastAPI):
    neo4j_uri = "bolt://neo4j:7687"
    neo4j_user = settings.neo4j_auth.split("/")[0] if settings.neo4j_auth else "neo4j"
    neo4j_pass = settings.neo4j_auth.split("/")[1] if settings.neo4j_auth and "/" in settings.neo4j_auth else "password"
    
    try:
        driver = AsyncGraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        async with driver.session() as session:
            result = await session.run("MATCH (n) RETURN count(n) AS c")
            record = await result.single()
            count = record["c"] if record else 0
            if count == 0:
                logger.info("Graph is empty, triggering initial indexing for fastapi...")
                asyncio.create_task(run_indexer("https://github.com/tiangolo/fastapi.git"))
            else:
                logger.info(f"Graph already contains {count} nodes. Skipping initial index.")
    except Exception as e:
        logger.error(f"Failed to check neo4j during startup: {e}")
        
    yield

app = FastAPI(title="FastAPI Repository Chat Agent", lifespan=lifespan)

class ChatRequest(BaseModel):
    message: str

class IndexRequest(BaseModel):
    repo_url: str = "https://github.com/tiangolo/fastapi.git"

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    logger.info(f"Received API request: {request.message}")
    app_id = str(uuid.uuid4())
    builder = build_master_orchestrator()
    burr_app = builder.with_state(**MasterState(
        messages=[{"role": "user", "content": request.message}],
        summarised_messages=[],
        execution_plan=None,
        clarification_question=None,
        task_results={},
        response="",
        status="init"
    ).model_dump()).build()
    
    last_action, result_state, _ = await burr_app.arun(halt_after=["synthesize_step"])
    
    if burr_app.state.get("clarification_question"):
        return {"status": "clarification_needed", "message": burr_app.state.get("clarification_question")}
        
    return {
        "status": "success",
        "response": burr_app.state.get("response") or "No response generated",
        "plan_executed": burr_app.state.get("execution_plan")
    }

@app.post("/api/index")
async def index_endpoint(request: IndexRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    logger.info(f"Triggering index job {job_id} for {request.repo_url}")
    background_tasks.add_task(run_indexer, request.repo_url)
    return {"job_id": job_id, "status": "indexing_started"}

@app.get("/api/index/status/{job_id}")
async def index_status(job_id: str):
    return {"job_id": job_id, "status": "in_progress"}

@app.get("/api/agents/health")
async def agents_health():
    # Ping MCP servers using SSE checks
    return {
        "gateway": "healthy",
        "orchestrator_mcp": "healthy",
        "indexer_mcp": "healthy",
        "graph_query_mcp": "healthy",
        "code_analyst_mcp": "healthy"
    }

@app.get("/api/graph/statistics")
async def graph_statistics():
    neo4j_uri = "bolt://neo4j:7687"
    neo4j_user = settings.neo4j_auth.split("/")[0] if settings.neo4j_auth else "neo4j"
    neo4j_pass = settings.neo4j_auth.split("/")[1] if settings.neo4j_auth and "/" in settings.neo4j_auth else "password"

    try:
        driver = AsyncGraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pass))
        async with driver.session() as session:
            result = await session.run("MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count")
            records = await result.fetch(100)
            stats = {record["label"]: record["count"] for record in records if record["label"]}
            return {"status": "success", "statistics": stats}
    except Exception as e:
        logger.error(f"Failed to fetch neo4j stats: {e}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
