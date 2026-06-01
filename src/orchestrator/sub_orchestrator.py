import os
import json
import litellm
from loguru import logger
from typing import cast
from burr.core import action, State, ApplicationBuilder, default, expr
from burr.integrations.pydantic import PydanticTypingSystem
from src.shared.models import SubOrchestratorState
from src.shared.mcp_utils import mcp_connection, extract_mcp_tools, PromptLoader
from src.shared.config import settings

# Observability and Tracking
from burr.tracking import client as burr_tclient
from burr.visibility import TracerFactory

@action.pydantic(reads=["agent_name", "system_prompt", "messages", "tools", "sse_url"], writes=["messages", "tool_calls", "response_content"])
async def chat_step(state: SubOrchestratorState, __tracer: TracerFactory) -> SubOrchestratorState:
    logger.info(f"SubOrchestrator {state.agent_name} executing chat_step")
    messages = state.messages
    tools = state.tools

    if not messages:
        system_prompt = PromptLoader.load("sub_orchestrator")
        messages = [
            {"role": "system", "content": system_prompt.format(agent_name=state.agent_name)}
        ]

    # Dynamically fetch tools from the MCP server
    if not tools:
        try:
            async with mcp_connection(state.sse_url) as session:
                tools = await extract_mcp_tools(session)
        except Exception as e:
            logger.exception(f"[{state.agent_name}] Failed to connect to MCP")
            state.response_content = f"Error connecting to tools: {e}"
            return state
            
    __tracer.log_attributes(available_tools=tools)

    # Get LLM response
    with __tracer("litellm_call", span_dependencies=[]):
        response = await litellm.acompletion(
            model=settings.groq_model,
            messages=messages,
            tools=tools if tools else None,
            tool_choice="auto" if tools else "none"
        )

    msg = response.choices[0].message
    new_messages = messages + [msg.model_dump(exclude_none=True)]
    
    state.messages = new_messages
    if msg.tool_calls:
        state.tool_calls = [tc.model_dump() for tc in msg.tool_calls]
        state.response_content = ""
    else:
        state.tool_calls = []
        state.response_content = msg.content or ""

    return state


@action.pydantic(reads=["tool_calls", "messages", "sse_url", "agent_name"], writes=["messages"])
async def tool_step(state: SubOrchestratorState, __tracer: TracerFactory) -> SubOrchestratorState:
    logger.info(f"SubOrchestrator {state.agent_name} executing tool_step")
    tool_calls = state.tool_calls
    messages = state.messages
    
    try:
        async with mcp_connection(state.sse_url) as session:
            for tc in tool_calls:
                with __tracer(f"mcp_tool_execution_{tc['function']['name']}", span_dependencies=[]):
                    try:
                        args = json.loads(tc["function"]["arguments"])
                        logger.info(f"[{state.agent_name}] Tool Request: {tc['function']['name']} | Args: {args}")
                        __tracer.log_attributes(tool_args=args)
                        
                        result = await session.call_tool(tc["function"]["name"], arguments=args)
                        
                        content = ""
                        for c in result.content:
                            if c.type == "text":
                                content += c.text + "\n"
                                
                        logger.info(f"[{state.agent_name}] Tool Response: {content}")
                        __tracer.log_attributes(tool_response=content)
                        
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "content": content
                        })
                    except Exception as e:
                        # Tool specific error (e.g., transient payload would be caught here)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "content": f"Error executing tool: {str(e)}"
                        })
    except Exception as e:
        # Connection error
        for tc in tool_calls:
             messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": tc["function"]["name"],
                "content": f"MCP Connection Error: {str(e)}"
            })
                
    state.messages = messages
    return state


@action.pydantic(reads=["response_content", "agent_name"], writes=["status"])
async def done_step(state: SubOrchestratorState, __tracer: TracerFactory) -> SubOrchestratorState:
    logger.info(f"SubOrchestrator {state.agent_name} executing done_step")
    state.status = "done"
    return state


def build_sub_orchestrator(agent_name: str) -> ApplicationBuilder:
    tracker = burr_tclient.LocalTrackingClient(project=f"opsly_assign_{agent_name}_orchestrator", storage_dir="/root/.burr")
    
    return (
        ApplicationBuilder()
        .with_actions(
            chat_step=chat_step,
            tool_step=tool_step,
            done_step=done_step
        )
        .with_transitions(
            ("chat_step", "tool_step", expr("len(tool_calls) > 0")),
            ("chat_step", "done_step"),
            ("tool_step", "chat_step")
        )
        .with_typing(PydanticTypingSystem(SubOrchestratorState))
        .with_tracker(tracker=tracker, use_otel_tracing=True)
        .with_entrypoint("chat_step")
    )
