import os
import asyncio
import instructor
from loguru import logger
from litellm import acompletion
from typing import Union
from burr.core import action, State, ApplicationBuilder, default, expr
from burr.integrations.pydantic import PydanticTypingSystem
from src.shared.models import MasterState, SubOrchestratorState, ExecutionPlan, ClarificationRequest, ReasoningStep
from src.shared.mcp_utils import PromptLoader
from .sub_orchestrator import build_sub_orchestrator

from src.shared.config import settings

# Observability and Tracking
import litellm
from burr.tracking import client as burr_tclient
from burr.visibility import TracerFactory

# Enable OpenTelemetry for litellm
litellm.callbacks = ["opentelemetry"]

# Apply instructor patch for structured outputs
client = instructor.from_litellm(acompletion)
MODEL = settings.groq_model


AGENT_URLS = {
    "graph_query": "http://graph_query:8001/sse",
    "code_analyst": "http://code_analyst:8002/sse",
    "indexer": "http://indexer:8003/sse"
}

@action.pydantic(reads=["messages"], writes=["messages", "execution_plan", "clarification_question"])
async def planner_step(state: MasterState, __tracer: TracerFactory) -> MasterState:
    logger.info("Executing planner_step")
    messages = state.messages

    if not messages or not any(m.get("role") == "system" for m in messages):
        system_prompt = PromptLoader.load("master_planner")
        messages = [{"role": "system", "content": system_prompt}] + messages

    # The planner must choose one of these models
    with __tracer("llm_planner_call", span_dependencies=[]):
        response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            response_model=Union[ExecutionPlan, ClarificationRequest, ReasoningStep],
            max_retries=3
        )

    if isinstance(response, ReasoningStep):
        # We append the thought and loop back.
        new_messages = messages + [{"role": "assistant", "content": f"Thinking: {response.thought}"}]
        state.messages = new_messages
        return state
        
    elif isinstance(response, ClarificationRequest):
        new_messages = messages + [{"role": "assistant", "content": response.question}]
        state.clarification_question = response.question
        state.messages = new_messages
        return state
        
    elif isinstance(response, ExecutionPlan):
        state.execution_plan = response.model_dump()
        return state


@action.pydantic(reads=["execution_plan"], writes=["task_results"])
async def execution_step(state: MasterState, __tracer: TracerFactory) -> MasterState:
    logger.info("Executing execution_step")
    plan = state.execution_plan
    tasks = plan["tasks"] if plan else []
    
    # In a real DAG we'd resolve dependencies. For MVP, we run concurrently.
    async def run_sub_agent(task):
        agent_name = task["target_agent"]
        sse_url = AGENT_URLS.get(agent_name)
        if not sse_url:
            return task["task_id"], f"Error: Unknown agent {agent_name}"
            
        app = build_sub_orchestrator(agent_name).with_state(SubOrchestratorState(
            agent_name=agent_name,
            sse_url=sse_url,
            messages=[{"role": "user", "content": task["instruction"]}],
            tools=[],
            tool_calls=[]
        )).build()
        
        last_action, result_state, _ = await app.arun(halt_after=["done_step"])
        return task["task_id"], getattr(result_state, "response_content", "No output")

    with __tracer("run_sub_agents", span_dependencies=[]):
        __tracer.log_attributes(execution_tasks=tasks)
        results = await asyncio.gather(*(run_sub_agent(t) for t in tasks))
    state.task_results = {k: v for k, v in results}
    
    return state


@action.pydantic(reads=["messages", "task_results"], writes=["response", "status", "messages"])
async def synthesize_step(state: MasterState, __tracer: TracerFactory) -> MasterState:
    logger.info("Executing synthesize_step")
    results = state.task_results
    messages = state.messages
    
    synthesis_prompt = "You are the final synthesizer. Combine these results into an answer for the user:\n"
    for tid, res in results.items():
        synthesis_prompt += f"Task {tid}:\n{res}\n\n"
        
    synth_message = {"role": "user", "content": synthesis_prompt}
    
    with __tracer("llm_synthesize_call", span_dependencies=[]):
        response = await acompletion(
            model=MODEL,
            messages=messages + [synth_message]
        )
    
    ans = response.choices[0].message.content
    state.messages = messages + [synth_message, {"role": "assistant", "content": ans}]
    state.response = ans
    state.status = "done"
    
    return state


def build_master_orchestrator() -> ApplicationBuilder:
    # Configure native Burr UI Tracking (writes to shared volume)
    tracker = burr_tclient.LocalTrackingClient(project="opsly_assign_master_orchestrator", storage_dir="/root/.burr")
    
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
        )
        .with_typing(PydanticTypingSystem(MasterState))
        .with_tracker(tracker=tracker, use_otel_tracing=True)
        .with_entrypoint("planner_step")
    )
