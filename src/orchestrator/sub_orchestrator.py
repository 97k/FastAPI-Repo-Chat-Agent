import os
import json
import litellm
from loguru import logger
from typing import cast
from burr.core import action, State, ApplicationBuilder, default, expr
from src.shared.models import SubOrchestratorState
from src.shared.mcp_utils import mcp_connection, extract_mcp_tools, PromptLoader
from src.shared.config import settings


@action(reads=["agent_name", "system_prompt", "messages", "tools", "sse_url"], writes=["messages", "tool_calls", "response_content"])
async def chat_step(state: State) -> tuple[dict, State]:
    logger.info(f"SubOrchestrator {state['agent_name']} executing chat_step")
    messages = state.get("messages", [])
    if not messages:
        system_prompt = PromptLoader.load("sub_orchestrator")
        messages = [
            {"role": "system", "content": system_prompt.format(agent_name=state["agent_name"])}
        ]

    # Dynamically fetch tools from the MCP server
    tools = state.get("tools", [])
    if not tools:
        try:
            async with mcp_connection(state["sse_url"]) as session:
                tools = await extract_mcp_tools(session)
        except Exception as e:
            print(f"[{state['agent_name']}] Failed to connect to MCP: {e}")
            tools = []

    # Get LLM response
    response = await litellm.acompletion(
        model=settings.groq_model,
        messages=messages,
        tools=tools if tools else None,
        tool_choice="auto" if tools else "none"
    )

    msg = response.choices[0].message
    new_messages = messages + [msg.model_dump(exclude_none=True)]
    
    updates = {"messages": new_messages}
    if msg.tool_calls:
        updates["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
        updates["response_content"] = ""
    else:
        updates["tool_calls"] = []
        updates["response_content"] = msg.content or ""

    return updates, state.update(**updates)


@action(reads=["tool_calls", "messages", "sse_url"], writes=["messages"])
async def tool_step(state: State) -> tuple[dict, State]:
    logger.info(f"SubOrchestrator {state['agent_name']} executing tool_step")
    tool_calls = state["tool_calls"]
    messages = state["messages"]
    
    try:
        async with mcp_connection(state["sse_url"]) as session:
            for tc in tool_calls:
                try:
                    args = json.loads(tc["function"]["arguments"])
                    result = await session.call_tool(tc["function"]["name"], arguments=args)
                    
                    content = ""
                    for c in result.content:
                        if c.type == "text":
                            content += c.text + "\n"
                            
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
                
    return {"messages": messages}, state.update(messages=messages)


@action(reads=["response_content"], writes=["status"])
async def done_step(state: State) -> tuple[dict, State]:
    logger.info(f"SubOrchestrator {state['agent_name']} executing done_step")
    return {"status": "done"}, state.update(status="done")


def build_sub_orchestrator() -> ApplicationBuilder:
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
        .with_entrypoint("chat_step")
    )
