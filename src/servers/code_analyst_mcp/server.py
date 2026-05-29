from mcp.server.fastmcp import FastMCP
import uvicorn

mcp = FastMCP("code_analyst")

@mcp.tool()
def analyze_code_block(file_path: str, start_line: int, end_line: int) -> str:
    """Read a specific block of code from disk and analyze its logical flow and bugs."""
    return f"Mock Analysis for {file_path}:{start_line}-{end_line}: The code checks the JWT signature and returns a 401 if expired. There are no obvious logical flaws."

app = mcp.sse_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
