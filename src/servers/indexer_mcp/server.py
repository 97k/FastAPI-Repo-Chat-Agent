from mcp.server.fastmcp import FastMCP
import uvicorn
import json

mcp = FastMCP("indexer")

@mcp.tool()
def extract_rich_context(file_path: str) -> str:
    """
    Parse a file to generate an AST representation and a rich semantic profile of its functions.
    This includes not just a brief summary, but side effects, database interactions, and constraints.
    """
    mock_ast = {
        "file": file_path,
        "classes": [
            {
                "name": "AuthMiddleware",
                "methods": [
                    {
                        "name": "validate_token",
                        "rich_profile": "Validates JWT token against Postgres DB. Handles ExpiredSignatureError by returning 401. Key side effects include updating the user's `last_login` timestamp."
                    }
                ]
            }
        ]
    }
    return json.dumps(mock_ast, indent=2)

app = mcp.sse_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8003)
