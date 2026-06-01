import os
import json
import litellm
import asyncio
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

@action.pydantic(reads=["agent_name", "system_prompt", "messages", "tools", "sse_url", "loop_count"], writes=["messages", "tool_calls", "response_content"])
async def chat_step(state: SubOrchestratorState, __tracer: TracerFactory) -> SubOrchestratorState:
    logger.info(f"SubOrchestrator {state.agent_name} executing chat_step")
    messages = state.messages
    tools = state.tools

    if not messages:
        system_prompt = PromptLoader.load(state.agent_name)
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

    if state.loop_count >= 10:
        messages.append({
            "role": "system",
            "content": "You have reached the maximum number of tool iterations. You MUST provide a final JSON response summarizing your findings now, without any further tool calls."
        })
        tools_to_pass = None
        tool_choice = "none"
    else:
        tools_to_pass = tools if tools else None
        tool_choice = "auto" if tools else "none"

    # Get LLM response
    with __tracer("litellm_call", span_dependencies=[]):
        response = await litellm.acompletion(
            model=settings.groq_model,
            messages=messages,
            tools=tools_to_pass,
            tool_choice=tool_choice
        )

    msg = response.choices[0].message
    new_messages = messages + [msg.model_dump(exclude_none=True)]
    
    state.messages = new_messages
    if msg.tool_calls and state.loop_count < 10:
        state.tool_calls = [tc.model_dump() for tc in msg.tool_calls]
        state.response_content = ""
    else:
        state.tool_calls = []
        state.response_content = msg.content or ""

    return state


@action.pydantic(reads=["tool_calls", "messages", "sse_url", "agent_name", "loop_count"], writes=["messages", "loop_count"])
async def tool_step(state: SubOrchestratorState, __tracer: TracerFactory) -> SubOrchestratorState:
    logger.info(f"SubOrchestrator {state.agent_name} executing tool_step")
    state.loop_count += 1
    tool_calls = state.tool_calls
    messages = state.messages
    
    try:
        async with mcp_connection(state.sse_url) as session:
            async def execute_tool(tc):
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
                        
                        return {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "content": content
                        }
                    except Exception as e:
                        return {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "content": f"Error executing tool: {str(e)}"
                        }

            results = await asyncio.gather(*(execute_tool(tc) for tc in tool_calls))
            messages.extend(results)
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


@action.pydantic(reads=["messages", "agent_name"], writes=["status", "response_content"])
async def done_step(state: SubOrchestratorState, __tracer: TracerFactory) -> SubOrchestratorState:
    logger.info(f"SubOrchestrator {state.agent_name} executing done_step for final synthesis")
    
    synthesis_messages = state.messages + [{
        "role": "user",
        "content": (
            f"You are the final synthesizer for the {state.agent_name} agent. "
            "Review all the previous tool calls and findings. Generate a comprehensive, "
            "highly detailed markdown report summarizing everything discovered. "
            "Do NOT use tools. Provide clear explanations, specific code paths/files found, "
            "and explicit recommendations for what should be updated or analyzed next by the Master Orchestrator."
        )
    }]
    
    with __tracer("litellm_synthesis_call", span_dependencies=[]):
        try:
            response = await litellm.acompletion(
                model=settings.groq_model,
                messages=synthesis_messages,
                tools=None,
                tool_choice="none"
            )
            logger.info(f"[{state.agent_name}] Synthesis raw response: {response}")
            content = response.choices[0].message.content
            
            if not content:
                logger.warning(f"[{state.agent_name}] Synthesis returned empty content. Message object: {response.choices[0].message}")
                state.response_content = str(response.choices[0].message)
            else:
                state.response_content = content
                
        except Exception as e:
            logger.error(f"Synthesis LLM call failed: {e}")
            state.response_content = f"Error during final synthesis: {e}"
            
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
