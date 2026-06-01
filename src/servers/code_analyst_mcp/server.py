import os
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

app = mcp.sse_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
