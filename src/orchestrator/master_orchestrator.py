import os
import asyncio
import instructor
from loguru import logger
from litellm import acompletion
from typing import Union
from burr.core import action, State, ApplicationBuilder, default, expr
from src.shared.models import MasterState, ExecutionPlan, ClarificationRequest, ReasoningStep
from src.shared.mcp_utils import PromptLoader
from .sub_orchestrator import build_sub_orchestrator

from src.shared.config import settings

# Apply instructor patch for structured outputs
client = instructor.from_litellm(acompletion)
MODEL = settings.groq_model


AGENT_URLS = {
    "graph_query": "http://localhost:8001/sse",
    "code_analyst": "http://localhost:8002/sse",
    "indexer": "http://localhost:8003/sse"
}

@action(reads=["messages"], writes=["messages", "execution_plan", "clarification_question"])
async def planner_step(state: State) -> tuple[dict, State]:
    logger.info("Executing planner_step")
    messages = state.get("messages", [])
    if not messages or not any(m.get("role") == "system" for m in messages):
        system_prompt = PromptLoader.load("master_planner")
        messages = [{"role": "system", "content": system_prompt}] + messages

    # The planner must choose one of these models
    response = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        response_model=Union[ExecutionPlan, ClarificationRequest, ReasoningStep],
        max_retries=3
    )

    if isinstance(response, ReasoningStep):
        # We append the thought and loop back.
        new_messages = messages + [{"role": "assistant", "content": f"Thinking: {response.thought}"}]
        return {"messages": new_messages}, state.update(messages=new_messages)
        
    elif isinstance(response, ClarificationRequest):
        new_messages = messages + [{"role": "assistant", "content": response.question}]
        return {"clarification_question": response.question, "messages": new_messages}, state.update(clarification_question=response.question, messages=new_messages)
        
    elif isinstance(response, ExecutionPlan):
        return {"execution_plan": response.model_dump()}, state.update(execution_plan=response.model_dump())


@action(reads=["execution_plan"], writes=["task_results"])
async def execution_step(state: State) -> tuple[dict, State]:
    logger.info("Executing execution_step")
    plan = state["execution_plan"]
    tasks = plan["tasks"]
    
    # In a real DAG we'd resolve dependencies. For MVP, we run concurrently.
    async def run_sub_agent(task):
        agent_name = task["target_agent"]
        sse_url = AGENT_URLS.get(agent_name)
        if not sse_url:
            return task["task_id"], f"Error: Unknown agent {agent_name}"
            
        app = build_sub_orchestrator().with_state(
            agent_name=agent_name,
            sse_url=sse_url,
            messages=[{"role": "user", "content": task["instruction"]}],
            tools=[],
            tool_calls=[]
        ).build()
        
        last_action, result_state, _ = await app.arun(halt_after=["done_step"])
        return task["task_id"], result_state.get("response_content", "No output")

    results = await asyncio.gather(*(run_sub_agent(t) for t in tasks))
    task_results = {k: v for k, v in results}
    
    return {"task_results": task_results}, state.update(task_results=task_results)


@action(reads=["messages", "task_results"], writes=["response", "status", "messages"])
async def synthesize_step(state: State) -> tuple[dict, State]:
    logger.info("Executing synthesize_step")
    results = state["task_results"]
    messages = state["messages"]
    
    synthesis_prompt = "You are the final synthesizer. Combine these results into an answer for the user:\n"
    for tid, res in results.items():
        synthesis_prompt += f"Task {tid}:\n{res}\n\n"
        
    synth_message = {"role": "user", "content": synthesis_prompt}
    
    response = await acompletion(
        model=MODEL,
        messages=messages + [synth_message]
    )
    
    ans = response.choices[0].message.content
    new_messages = messages + [synth_message, {"role": "assistant", "content": ans}]
    
    return {"response": ans, "status": "done", "messages": new_messages}, state.update(response=ans, status="done", messages=new_messages)


def build_master_orchestrator() -> ApplicationBuilder:
    return (
        ApplicationBuilder()
        .with_actions(
            planner_step=planner_step,
            execution_step=execution_step,
            synthesize_step=synthesize_step
        )
        .with_transitions(
            ("planner_step", "execution_step", expr("execution_plan != None")),
            ("planner_step", "planner_step"),
            ("execution_step", "synthesize_step")
            # Clarification would branch out here, for now it halts/waits
        )
        .with_entrypoint("planner_step")
    )
