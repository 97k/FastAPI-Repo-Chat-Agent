import os
import json
from pathlib import Path
from contextlib import asynccontextmanager
from mcp import ClientSession
from mcp.client.sse import sse_client

class PromptLoader:
    @staticmethod
    def load(prompt_name: str) -> str:
        """Load a system prompt from the config/prompts directory."""
        # Find project root relative to this file (src/shared/mcp_utils.py)
        # -> src -> opsly_assign root
        base_dir = Path(__file__).parent.parent.parent.resolve()
        prompt_path = base_dir / "config" / "prompts" / f"{prompt_name}.txt"
        
        if not prompt_path.exists():
            return f"Error: System Prompt '{prompt_name}' not found at {prompt_path}"
            
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()


@asynccontextmanager
async def mcp_connection(sse_url: str) -> ClientSession:
    """Connect to an MCP Server over SSE."""
    async with sse_client(sse_url) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            yield session


async def extract_mcp_tools(session: ClientSession) -> list[dict]:
    """Extract standard OpenAI compatible tool schema from MCP session."""
    tools_response = await session.list_tools()
    tools = []
    for t in tools_response.tools:
        tools.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.inputSchema
            }
        })
    return tools
