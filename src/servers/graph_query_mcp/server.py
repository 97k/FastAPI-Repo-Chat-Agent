from mcp.server.fastmcp import FastMCP
import uvicorn

mcp = FastMCP("graph_query")

@mcp.tool()
def execute_cypher(query: str) -> str:
    """Execute a Cypher query against the Neo4j AST graph to find class or function structures."""
    if "syntax error" in query.lower():
        # Non-transient: LLM must correct its query
        return "Error: Invalid Cypher syntax. Please review the schema."
    if "timeout" in query.lower():
        # Transient payload: Burr should retry programmatically
        return '{"isError": true, "transient": true, "message": "Database connection timeout."}'
        
    return f"Mock Graph Result for '{query}': Found Class 'AuthMiddleware' in src/auth.py"

app = mcp.sse_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
