import os
import glob
from pathlib import Path
from mcp.server.fastmcp import FastMCP
import uvicorn
from loguru import logger
from litellm import acompletion
import litellm
from src.shared.logger_setup import configure_logging
from src.shared.config import settings

configure_logging("code_analyst")

# Enable OpenTelemetry Tracing
litellm.callbacks = ["opentelemetry"]

mcp = FastMCP("code_analyst", host="0.0.0.0")

MODEL = settings.groq_model

# We set litellm key environment variables dynamically using the config
os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
os.environ["GROQ_API_KEY"] = settings.groq_api_key

async def _analyze_with_llm(prompt: str) -> str:
    try:
        response = await acompletion(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are an expert Python Code Analyst. Provide deep semantic analysis of the code provided."},
                {"role": "user", "content": prompt}
            ],
            max_retries=1
        )
        result = response.choices[0].message.content
        logger.info(f"LLM analysis completed | Result length: {len(result)}")
        return result
    except Exception as e:
        logger.error(f"LLM Error: {e}")
        return f"Error analyzing code: {str(e)}"

@mcp.tool()
async def analyze_function(code: str) -> str:
    """
    Perform deep analysis of a function's logic.
    Returns a rich semantic profile detailing what it does, side effects, constraints, and databases.
    """
    logger.info(f"Tool executed: analyze_function | Args: code_length={len(code)}")
    prompt = f"""
    Analyze the following Python function. Identify its core logic, any side effects (like state changes, DB writes),
    error handling, and architectural constraints. Return a concise, rich semantic profile summary.
    
    Code:
    {code}
    """
    return await _analyze_with_llm(prompt)

@mcp.tool()
async def analyze_class(code: str) -> str:
    """
    Perform comprehensive analysis of a class.
    Returns details on class responsibility, patterns, state management, and key methods.
    """
    logger.info(f"Tool executed: analyze_class | Args: code_length={len(code)}")
    prompt = f"""
    Analyze the following Python class. What is its main responsibility? What design patterns does it use?
    How does it manage state? Describe its key methods. Return a rich semantic profile.
    
    Code:
    {code}
    """
    return await _analyze_with_llm(prompt)

@mcp.tool()
async def explain_implementation(code: str) -> str:
    """
    Explain how complex code logic works in plain English.
    """
    logger.info(f"Tool executed: explain_implementation | Args: code_length={len(code)}")
    prompt = f"Explain step-by-step how the following code works:\n\n{code}"
    return await _analyze_with_llm(prompt)

@mcp.tool()
async def find_patterns(code: str) -> str:
    """
    Detect design patterns or architectural styles in the code.
    """
    logger.info(f"Tool executed: find_patterns | Args: code_length={len(code)}")
    prompt = f"Identify any software design patterns (e.g., Singleton, Factory, Dependency Injection, Middleware) in this code:\n\n{code}"
    return await _analyze_with_llm(prompt)

@mcp.tool()
async def get_code_snippet(file_path_or_glob: str, entity_name: str = "") -> str:
    """
    Retrieves the raw code from the mounted /repo_data volume.
    You can provide an exact file path or a glob pattern (e.g., '**/login.py').
    If entity_name is provided, it will try to return the relevant block (simple textual search),
    otherwise it returns the whole file contents.
    """
    logger.info(f"Tool executed: get_code_snippet | Args: file={file_path_or_glob}, entity={entity_name}")
    repo_dir = Path("/repo_data")
    
    # Try exact match first
    target_file = repo_dir / file_path_or_glob
    if not target_file.exists():
        # Try glob
        matches = list(repo_dir.rglob(file_path_or_glob))
        if not matches:
            return f"Error: Could not find file matching {file_path_or_glob} in /repo_data"
        target_file = matches[0]

    try:
        with open(target_file, "r", encoding="utf-8") as f:
            content = f.read()
            
        if entity_name and entity_name in content:
            # Simple heuristic: grab a few lines around the entity
            lines = content.split('\n')
            start_idx = max(0, [i for i, l in enumerate(lines) if entity_name in l][0] - 2)
            end_idx = min(len(lines), start_idx + 50) # Return ~50 lines
            snippet = "\n".join(lines[start_idx:end_idx])
            return f"--- Snippet from {target_file.name} ---\n{snippet}\n..."
            
        return f"--- Full file {target_file.name} ---\n{content}"
    except Exception as e:
        return f"Error reading file: {str(e)}"

@mcp.tool()
async def list_files(directory: str = "", recursive: bool = True) -> str:
    """
    List files in the specified directory inside the repository.
    Use this to explore the project structure before reading specific files.
    Set recursive=True to list all files in subdirectories.
    """
    logger.info(f"Tool executed: list_files | Args: directory={directory}, recursive={recursive}")
    repo_dir = Path("/repo_data")
    target_dir = repo_dir / directory
    
    if not target_dir.exists() or not target_dir.is_dir():
        return f"Error: Directory '{directory}' not found in repository."
        
    try:
        if recursive:
            files = [str(p.relative_to(repo_dir)) for p in target_dir.rglob("*") if p.is_file() and not p.name.endswith(".pyc") and ".git" not in p.parts]
        else:
            files = [str(p.relative_to(repo_dir)) for p in target_dir.glob("*") if p.is_file() and not p.name.endswith(".pyc") and ".git" not in p.parts]
            
        if not files:
            return "No files found in this directory."
            
        # Truncate if too many files
        if len(files) > 100:
            return "\n".join(files[:100]) + f"\n... and {len(files)-100} more files. Please specify a more targeted directory."
            
        return "\n".join(files)
    except Exception as e:
        return f"Error listing files: {str(e)}"
async def compare_implementation(code_a: str, code_b: str) -> str:
    """
    Compare two different code implementations.
    """
    logger.info("Tool executed: compare_implementation")
    prompt = f"Compare the following two implementations. Discuss trade-offs, security, and performance differences.\n\nImplementation A:\n{code_a}\n\nImplementation B:\n{code_b}"
    return await _analyze_with_llm(prompt)

app = mcp.sse_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
